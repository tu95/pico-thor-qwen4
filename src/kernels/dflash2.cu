#include "dflash2.cuh"
#include "dense.cuh"

#include <cfloat>

namespace pico {
namespace {

// Full 128-dim NeoX RoPE for DFlash2 (theta = 1e7, pairs (d, d+64) for d=0..63)
__device__ __forceinline__ void apply_rope128_pair(float& x0, float& x1, int pos, int d) {
    float freq = powf(kRopeTheta, -(float)(2 * d) / (float)kDfHeadDim);
    float ang  = (float)pos * freq;
    float s, c;
    __sincosf(ang, &s, &c);
    float y0 = x0 * c - x1 * s;
    float y1 = x1 * c + x0 * s;
    x0 = y0;
    x1 = y1;
}

// ============================================================================
// 1. Plain RMSNorm + RoPE128 for DFlash2 Q/K, and Ring KV Write for Context
// ============================================================================
__global__ void k_df_ctx_kv_store(const __nv_bfloat16* __restrict__ k_in,    // [n_tok, 2, 128]
                                  const __nv_bfloat16* __restrict__ v_in,    // [n_tok, 2, 128]
                                  const __nv_bfloat16* __restrict__ w_knorm, // [128] plain w!
                                  __nv_bfloat16* __restrict__ k_ring_l,      // [kDfRingCap, 2, 128]
                                  __nv_bfloat16* __restrict__ v_ring_l,      // [kDfRingCap, 2, 128]
                                  int pos_start) {
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0..1
    const int d = threadIdx.x; // 0..127
    const int pos = pos_start + t;
    const int rpos = pos % kDfRingCap;

    const __nv_bfloat16* rk = k_in + ((size_t)t * kDfKVHeads + h) * 128;
    const __nv_bfloat16* rv = v_in + ((size_t)t * kDfKVHeads + h) * 128;

    float kv = bf16_to_f32(rk[d]);
    __shared__ float sm_k[128], sm_red[4];
    float ss = warp_reduce_sum(kv * kv);
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) sm_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? sm_red[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) sm_red[0] = rsqrtf(s / 128.0f + kRmsEps);
    }
    __syncthreads();
    sm_k[d] = kv * sm_red[0] * bf16_to_f32(__ldg(w_knorm + d));
    __syncthreads();

    __nv_bfloat16* k_dst = k_ring_l + ((size_t)rpos * kDfKVHeads + h) * 128;
    __nv_bfloat16* v_dst = v_ring_l + ((size_t)rpos * kDfKVHeads + h) * 128;
    if (d < 64) {
        float x0 = sm_k[d], x1 = sm_k[d + 64];
        apply_rope128_pair(x0, x1, pos, d);
        k_dst[d]      = f32_to_bf16(x0);
        k_dst[d + 64] = f32_to_bf16(x1);
    }
    v_dst[d] = rv[d];
}

struct DfCtxStoreDesc {
    __nv_bfloat16* k_ring[kMaxSlots];
    __nv_bfloat16* v_ring[kMaxSlots];
    int            pos_start[kMaxSlots];
    int            tok_off[kMaxSlots];
    int            n_tok[kMaxSlots];
    int            B;
};

__global__ void k_df_ctx_kv_store_batch(const __nv_bfloat16* __restrict__ k_in,    // [total_tok, 2, 128]
                                        const __nv_bfloat16* __restrict__ v_in,    // [total_tok, 2, 128]
                                        const __nv_bfloat16* __restrict__ w_knorm, // [128] plain w!
                                        DfCtxStoreDesc desc) {
    const int gt = blockIdx.x;
    const int h  = blockIdx.y; // 0..1
    const int d  = threadIdx.x; // 0..127

    int slot = -1;
    int lt   = 0;
    for (int i = 0; i < desc.B; ++i) {
        if (gt >= desc.tok_off[i] && gt < desc.tok_off[i] + desc.n_tok[i]) {
            slot = i;
            lt   = gt - desc.tok_off[i];
            break;
        }
    }
    if (slot < 0) return;

    const int pos  = desc.pos_start[slot] + lt;
    const int rpos = pos % kDfRingCap;

    const __nv_bfloat16* rk = k_in + ((size_t)gt * kDfKVHeads + h) * 128;
    const __nv_bfloat16* rv = v_in + ((size_t)gt * kDfKVHeads + h) * 128;

    float kv = bf16_to_f32(rk[d]);
    __shared__ float sm_k[128], sm_red[4];
    float ss = warp_reduce_sum(kv * kv);
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) sm_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? sm_red[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) sm_red[0] = rsqrtf(s / 128.0f + kRmsEps);
    }
    __syncthreads();
    sm_k[d] = kv * sm_red[0] * bf16_to_f32(__ldg(w_knorm + d));
    __syncthreads();

    __nv_bfloat16* k_dst = desc.k_ring[slot] + ((size_t)rpos * kDfKVHeads + h) * 128;
    __nv_bfloat16* v_dst = desc.v_ring[slot] + ((size_t)rpos * kDfKVHeads + h) * 128;
    if (d < 64) {
        float x0 = sm_k[d], x1 = sm_k[d + 64];
        apply_rope128_pair(x0, x1, pos, d);
        k_dst[d]      = f32_to_bf16(x0);
        k_dst[d + 64] = f32_to_bf16(x1);
    }
    v_dst[d] = rv[d];
}

__global__ void k_df_qk_norm_rope(__nv_bfloat16* __restrict__ q_buf,         // [8, 16, 128]
                                  __nv_bfloat16* __restrict__ k_buf,         // [8, 2, 128]
                                  const __nv_bfloat16* __restrict__ w_qnorm, // [128] plain w
                                  const __nv_bfloat16* __restrict__ w_knorm, // [128] plain w
                                  int pos_anchor,
                                  const StepMeta* __restrict__ d_meta) {
    const int pa = d_meta ? d_meta->pos_start : pos_anchor;
    const int t = blockIdx.x;    // 0..7
    const int h = blockIdx.y;    // 0..15 -> Q, 16..17 -> K
    const int d = threadIdx.x;   // 0..127
    const bool is_k = (h >= kDfQHeads);
    __nv_bfloat16* ptr = is_k
        ? (k_buf + ((size_t)t * kDfKVHeads + (h - kDfQHeads)) * 128)
        : (q_buf + ((size_t)t * kDfQHeads + h) * 128);
    const __nv_bfloat16* wn = is_k ? w_knorm : w_qnorm;

    float v = bf16_to_f32(ptr[d]);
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
    sm[d] = v * sm_red[0] * bf16_to_f32(__ldg(wn + d));
    __syncthreads();
    if (d < 64) {
        float x0 = sm[d], x1 = sm[d + 64];
        apply_rope128_pair(x0, x1, pa + t, d);
        ptr[d]      = f32_to_bf16(x0);
        ptr[d + 64] = f32_to_bf16(x1);
    }
}

// ============================================================================
// 2. Vectorized uint4 Dynamic 2-Tap Group-16 Grouped Causal Convolution across 8-Token Block
//    All 8 BF16 elements in a thread's uint4 belong to the EXACT same group g = threadIdx.x >> 1!
//    Grid = (B * 8), Block = 256 (256 * 8 = 2048 channels!)
// ============================================================================
__global__ void k_df_grouped_conv_u4(const __nv_bfloat16* __restrict__ x,     // [T_tot, 2048]
                                     const __nv_bfloat16* __restrict__ coeff, // [T_tot, 2, 2, 128]
                                     const __nv_bfloat16* __restrict__ base,  // [2, 2, 2048]
                                     __nv_bfloat16* __restrict__ out,         // [T_tot, 2048]
                                     int side,
                                     int blk = kDfBlock) {
    const int tg = blockIdx.x;  // 0 .. B*blk-1
    const int tl = tg % blk;    // 0..blk-1 within slot block
    const int tx = threadIdx.x; // 0..255 -> channels [tx*8 .. tx*8+7]
    const int g  = tx >> 1;     // group 0..127 (all 8 lanes share same group_size=16!)

    const __nv_bfloat16* base_s  = base  + (size_t)side * 2 * kHidden;
    const __nv_bfloat16* coeff_t = coeff + ((size_t)tg * 2 + side) * 2 * kDfConvNGroups;

    const float cf0 = bf16_to_f32(__ldg(coeff_t + 0 * kDfConvNGroups + g));
    const uint4 b0v = __ldg(reinterpret_cast<const uint4*>(base_s + 0 * kHidden) + tx);
    const uint4 x0v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)tg * kHidden) + tx);
    const __nv_bfloat162* b0p = reinterpret_cast<const __nv_bfloat162*>(&b0v);
    const __nv_bfloat162* x0p = reinterpret_cast<const __nv_bfloat162*>(&x0v);

    float acc[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 bf = __bfloat1622float2(b0p[j]);
        float2 xf = __bfloat1622float2(x0p[j]);
        acc[j * 2 + 0] = (bf.x + cf0) * xf.x;
        acc[j * 2 + 1] = (bf.y + cf0) * xf.y;
    }

    if (tl >= 1) {
        const float cf1 = bf16_to_f32(__ldg(coeff_t + 1 * kDfConvNGroups + g));
        const uint4 b1v = __ldg(reinterpret_cast<const uint4*>(base_s + 1 * kHidden) + tx);
        const uint4 x1v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)(tg - 1) * kHidden) + tx);
        const __nv_bfloat162* b1p = reinterpret_cast<const __nv_bfloat162*>(&b1v);
        const __nv_bfloat162* x1p = reinterpret_cast<const __nv_bfloat162*>(&x1v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 bf = __bfloat1622float2(b1p[j]);
            float2 xf = __bfloat1622float2(x1p[j]);
            acc[j * 2 + 0] = fmaf(bf.x + cf1, xf.x, acc[j * 2 + 0]);
            acc[j * 2 + 1] = fmaf(bf.y + cf1, xf.y, acc[j * 2 + 1]);
        }
    }

    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        op[j] = __floats2bfloat162_rn(acc[j * 2 + 0], acc[j * 2 + 1]);
    }
    reinterpret_cast<uint4*>(out + (size_t)tg * kHidden)[tx] = ov;
}

// Fused side=1 Grouped Conv + Residual Add (+ optional Plain RMSNorm!) -> eliminates 15 launches in DFlash2!
__global__ void k_df_grouped_conv_add_norm_u4(const __nv_bfloat16* __restrict__ x,      // [T_tot, 2048]
                                              const __nv_bfloat16* __restrict__ coeff,  // [T_tot, 2, 2, 128]
                                              const __nv_bfloat16* __restrict__ base,   // [2, 2, 2048]
                                              __nv_bfloat16* __restrict__ residual,     // [T_tot, 2048] in/out
                                              const __nv_bfloat16* __restrict__ norm_w, // [2048] or nullptr
                                              __nv_bfloat16* __restrict__ norm_out,     // [T_tot, 2048] or nullptr
                                              int blk = kDfBlock) {
    const int tg = blockIdx.x;
    const int tl = tg % blk;
    const int tx = threadIdx.x;
    const int g  = tx >> 1;

    const __nv_bfloat16* base_s  = base  + (size_t)1 * 2 * kHidden;
    const __nv_bfloat16* coeff_t = coeff + ((size_t)tg * 2 + 1) * 2 * kDfConvNGroups;

    const float cf0 = bf16_to_f32(__ldg(coeff_t + 0 * kDfConvNGroups + g));
    const uint4 b0v = __ldg(reinterpret_cast<const uint4*>(base_s + 0 * kHidden) + tx);
    const uint4 x0v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)tg * kHidden) + tx);
    const __nv_bfloat162* b0p = reinterpret_cast<const __nv_bfloat162*>(&b0v);
    const __nv_bfloat162* x0p = reinterpret_cast<const __nv_bfloat162*>(&x0v);

    float acc[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 bf = __bfloat1622float2(b0p[j]);
        float2 xf = __bfloat1622float2(x0p[j]);
        acc[j * 2 + 0] = (bf.x + cf0) * xf.x;
        acc[j * 2 + 1] = (bf.y + cf0) * xf.y;
    }
    if (tl >= 1) {
        const float cf1 = bf16_to_f32(__ldg(coeff_t + 1 * kDfConvNGroups + g));
        const uint4 b1v = __ldg(reinterpret_cast<const uint4*>(base_s + 1 * kHidden) + tx);
        const uint4 x1v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)(tg - 1) * kHidden) + tx);
        const __nv_bfloat162* b1p = reinterpret_cast<const __nv_bfloat162*>(&b1v);
        const __nv_bfloat162* x1p = reinterpret_cast<const __nv_bfloat162*>(&x1v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 bf = __bfloat1622float2(b1p[j]);
            float2 xf = __bfloat1622float2(x1p[j]);
            acc[j * 2 + 0] = fmaf(bf.x + cf1, xf.x, acc[j * 2 + 0]);
            acc[j * 2 + 1] = fmaf(bf.y + cf1, xf.y, acc[j * 2 + 1]);
        }
    }

    uint4* rp = reinterpret_cast<uint4*>(residual + (size_t)tg * kHidden) + tx;
    uint4 rv = *rp;
    __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&rv);
    float2 rf[4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        __nv_bfloat162 cv = __floats2bfloat162_rn(acc[j * 2 + 0], acc[j * 2 + 1]);
        float2 cf = __bfloat1622float2(cv);
        float2 rr = __bfloat1622float2(r2[j]);
        r2[j] = __floats2bfloat162_rn(rr.x + cf.x, rr.y + cf.y);
        rf[j] = __bfloat1622float2(r2[j]);
        ss = fmaf(rf[j].x, rf[j].x, fmaf(rf[j].y, rf[j].y, ss));
    }
    *rp = rv;

    if (norm_w && norm_out) {
        __shared__ float sm[8];
        const int lane = tx & 31, wid = tx >> 5;
        ss = warp_reduce_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        if (wid == 0) {
            float v = warp_reduce_sum((lane < 8) ? sm[lane] : 0.0f);
            if (lane == 0) sm[0] = rsqrtf(v / (float)kHidden + kRmsEps);
        }
        __syncthreads();
        const float inv = sm[0];
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(norm_w) + tx);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wp[j]);
            op[j] = __floats2bfloat162_rn(rf[j].x * inv * wf.x, rf[j].y * inv * wf.y);
        }
        reinterpret_cast<uint4*>(norm_out + (size_t)tg * kHidden)[tx] = ov;
    }
}

// ============================================================================
// 3. GQA-8 Shared-KV Split-14 Tensor Core (mma_f16) Sliding-Window FlashAttention!
//    Grid = (kDfSplits=14, kDfKVHeads=2) = 28 CTAs (exact 2.0 waves on 14 SMs!)
//    Block = 256 (8 warps = ALL 8 query tokens j=0..7 across ALL 8 Q heads of KV head kvh!)
//    Reads k_ring/v_ring ONCE per KV head (8x LESS KV bandwidth!), 26.8 KiB static SMEM, 0 spills!
// ============================================================================
__global__ void k_df_sliding_attn_mma_split1(const __nv_bfloat16* __restrict__ q_buf,    // [8, 16, 128]
                                             const __nv_bfloat16* __restrict__ k_buf,    // [8, 2, 128]
                                             const __nv_bfloat16* __restrict__ v_buf,    // [8, 2, 128]
                                             const __nv_bfloat16* __restrict__ k_ring_l, // [kDfRingCap, 2, 128]
                                             const __nv_bfloat16* __restrict__ v_ring_l, // [kDfRingCap, 2, 128]
                                             float* __restrict__ split_o,                // [8*16, 14, 128]
                                             float* __restrict__ split_ml,               // [8*16, 14, 2]
                                             int pos_anchor,
                                             const StepMeta* __restrict__ d_meta) {
    constexpr int kTile = 16;
    constexpr int kKS   = 136; // +8 pad -> 272B = 4 mod 32 banks -> ZERO 8-way bank conflicts!
    constexpr int kVtS  = 18;  // +2 pad -> 36B = 9 banks (gcd(9,32)=1 -> 0 read conflicts!)
    const int pa   = d_meta ? d_meta->pos_start : pos_anchor;
    const int sp   = blockIdx.x;        // 0..13
    const int kvh  = blockIdx.y;        // 0..1
    const int wid  = threadIdx.x >> 5;  // 0..7 -> query token j!
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;         // 0..7
    const int tid  = lane & 3;          // 0..3

    const int base_ctx = max(0, pa - (kDfWindow - 1));
    const int ctx_len  = pa - base_ctx;
    const int n_union  = ctx_len + kDfBlock;
    const int chunk    = (n_union + kDfSplits - 1) / kDfSplits;
    const int i_beg    = sp * chunk;
    const int i_end    = min(n_union, i_beg + chunk);

    if (i_beg >= i_end) {
        if (lane < 8) {
            const int jqh = wid * kDfQHeads + kvh * 8 + lane;
            split_ml[((size_t)jqh * kDfSplits + sp) * 2 + 0] = -FLT_MAX;
            split_ml[((size_t)jqh * kDfSplits + sp) * 2 + 1] = 0.0f;
        }
        return;
    }

    __shared__ __half  sm_q[8][8][kKS];    // 17 KiB
    __shared__ __half  sm_k[kTile][kKS];   // 4.25 KiB
    __shared__ __half  sm_vt[128][kVtS];   // 4.5 KiB
    __shared__ __half  sm_p[8][8][kVtS];   // 2.25 KiB
    __shared__ uint8_t sm_mask[kTile];     // 16 B

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    // Load Q[8 tokens, 8 Q heads, 128 dims] = 4096 pairs -> 16 iters/thread
    for (int idx = threadIdx.x; idx < 8 * 8 * 64; idx += 256) {
        int j  = idx >> 9;
        int q  = (idx >> 6) & 7;
        int d2 = (idx & 63) * 2;
        int qh = kvh * 8 + q;
        const __nv_bfloat162 q2 = *reinterpret_cast<const __nv_bfloat162*>(
            q_buf + ((size_t)j * kDfQHeads + qh) * 128 + d2);
        float2 qf = __bfloat1622float2(q2);
        qf.x = fminf(fmaxf(qf.x * kInvSqrt128, -65000.0f), 65000.0f);
        qf.y = fminf(fmaxf(qf.y * kInvSqrt128, -65000.0f), 65000.0f);
        *reinterpret_cast<__half2*>(&sm_q[j][q][d2]) = __float22half2_rn(qf);
    }
    __syncthreads();

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f,     l1 = 0.0f;
    float acc[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[r][k] = 0.0f;
    }

    const int b_ld = threadIdx.x >> 4; // 0..15 -> 16 KV rows in 1 pass!
    const int c_u4 = threadIdx.x & 15; // 0..15 -> 8 BF16/thread = 128 dims!
    const int d0   = c_u4 * 8;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const __half z_h = __float2half(0.0f);
    const uint8_t j_bit = (uint8_t)(1u << wid);

    for (int i0 = i_beg; i0 < i_end; i0 += kTile) {
        const int nb = min(kTile, i_end - i0);
        // 1) Coalesced 128-bit uint4 load of 16 BF16 K and V vectors ONCE across all 8 Q heads x 8 tokens!
        if (b_ld < nb) {
            const int i = i0 + b_ld;
            const __nv_bfloat16* kp;
            const __nv_bfloat16* vp;
            uint8_t mask;
            if (i < ctx_len) {
                const int pos_i = base_ctx + i;
                const int rp = pos_i % kDfRingCap;
                kp = k_ring_l + ((size_t)rp * kDfKVHeads + kvh) * 128;
                vp = v_ring_l + ((size_t)rp * kDfKVHeads + kvh) * 128;
                const int max_j = min(7, pos_i + (kDfWindow - 1) - pa);
                mask = (max_j >= 0) ? (uint8_t)((1u << (max_j + 1)) - 1u) : 0u;
            } else {
                const int bj = i - ctx_len;
                kp = k_buf + ((size_t)bj * kDfKVHeads + kvh) * 128;
                vp = v_buf + ((size_t)bj * kDfKVHeads + kvh) * 128;
                mask = (uint8_t)(0xFFu & ~((1u << bj) - 1u));
            }
            if (c_u4 == 0) sm_mask[b_ld] = mask;
            uint4 kh = bf16x8_to_f16x8_clamped(__ldg(reinterpret_cast<const uint4*>(kp) + c_u4));
            uint4 vh = bf16x8_to_f16x8_clamped(__ldg(reinterpret_cast<const uint4*>(vp) + c_u4));
            *reinterpret_cast<uint4*>(&sm_k[b_ld][d0]) = kh;
            const __half* vp_h = reinterpret_cast<const __half*>(&vh);
#pragma unroll
            for (int u = 0; u < 8; ++u) sm_vt[d0 + u][b_ld] = vp_h[u];
        } else {
            if (c_u4 == 0) sm_mask[b_ld] = 0u;
            *reinterpret_cast<uint4*>(&sm_k[b_ld][d0]) = z4;
#pragma unroll
            for (int u = 0; u < 8; ++u) sm_vt[d0 + u][b_ld] = z_h;
        }
        __syncthreads();

        // 2) Each warp wid (= query token j) independently runs QK^T + Warp-Shuffle Softmax + PV!
        const bool ok0 = (gid < nb) && ((sm_mask[gid] & j_bit) != 0u);
        const bool ok1 = ((gid + 8) < nb) && ((sm_mask[gid + 8] & j_bit) != 0u);
        if (__ballot_sync(0xFFFFFFFFu, ok0 || ok1) != 0u) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                const int c0 = ki * 16 + tid * 2;
                const int c8 = c0 + 8;
                uint32_t a[4] = {
                    *reinterpret_cast<const uint32_t*>(&sm_k[gid    ][c0]),
                    *reinterpret_cast<const uint32_t*>(&sm_k[gid + 8][c0]),
                    *reinterpret_cast<const uint32_t*>(&sm_k[gid    ][c8]),
                    *reinterpret_cast<const uint32_t*>(&sm_k[gid + 8][c8])
                };
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_q[wid][gid][c0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_q[wid][gid][c8]);
                mma_f16_m16n8k16(s, a, b0, b1);
            }
            if (!ok0) { s[0] = -FLT_MAX; s[1] = -FLT_MAX; }
            if (!ok1) { s[2] = -FLT_MAX; s[3] = -FLT_MAX; }

            float tm0 = fmaxf(s[0], s[2]);
            float tm1 = fmaxf(s[1], s[3]);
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

            const float p0 = (ok0 && new_m0 != -FLT_MAX) ? __expf(s[0] - new_m0) : 0.0f;
            const float p1 = (ok0 && new_m1 != -FLT_MAX) ? __expf(s[1] - new_m1) : 0.0f;
            const float p2 = (ok1 && new_m0 != -FLT_MAX) ? __expf(s[2] - new_m0) : 0.0f;
            const float p3 = (ok1 && new_m1 != -FLT_MAX) ? __expf(s[3] - new_m1) : 0.0f;

            float tl0 = p0 + p2;
            float tl1 = p1 + p3;
            tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 16);
            tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 8);
            tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 4);
            tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 16);
            tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 8);
            tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 4);

            l0 = fmaf(l0, al0, tl0); m0 = new_m0;
            l1 = fmaf(l1, al1, tl1); m1 = new_m1;

            sm_p[wid][tid * 2 + 0][gid    ] = __float2half_rn(p0);
            sm_p[wid][tid * 2 + 1][gid    ] = __float2half_rn(p1);
            sm_p[wid][tid * 2 + 0][gid + 8] = __float2half_rn(p2);
            sm_p[wid][tid * 2 + 1][gid + 8] = __float2half_rn(p3);
            __syncwarp(0xFFFFFFFFu);

            const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sm_p[wid][gid][tid * 2 + 0]);
            const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sm_p[wid][gid][tid * 2 + 8]);
#pragma unroll
            for (int dv_t = 0; dv_t < 8; ++dv_t) {
                acc[dv_t][0] *= al0; acc[dv_t][1] *= al1;
                acc[dv_t][2] *= al0; acc[dv_t][3] *= al1;
                const int dv0 = dv_t * 16 + gid;
                const int dv1 = dv0 + 8;
                uint32_t va[4] = {
                    *reinterpret_cast<const uint32_t*>(&sm_vt[dv0][tid * 2 + 0]),
                    *reinterpret_cast<const uint32_t*>(&sm_vt[dv1][tid * 2 + 0]),
                    *reinterpret_cast<const uint32_t*>(&sm_vt[dv0][tid * 2 + 8]),
                    *reinterpret_cast<const uint32_t*>(&sm_vt[dv1][tid * 2 + 8])
                };
                mma_f16_m16n8k16(acc[dv_t], va, pb0, pb1);
            }
        }
        __syncthreads();
    }

    const int jqh0 = wid * kDfQHeads + kvh * 8 + tid * 2 + 0;
    const int jqh1 = jqh0 + 1;
    float* so0 = split_o + ((size_t)jqh0 * kDfSplits + sp) * 128;
    float* so1 = split_o + ((size_t)jqh1 * kDfSplits + sp) * 128;
#pragma unroll
    for (int dv_t = 0; dv_t < 8; ++dv_t) {
        const int dv0 = dv_t * 16 + gid;
        const int dv1 = dv0 + 8;
        so0[dv0] = acc[dv_t][0];
        so1[dv0] = acc[dv_t][1];
        so0[dv1] = acc[dv_t][2];
        so1[dv1] = acc[dv_t][3];
    }
    if (gid == 0) {
        split_ml[((size_t)jqh0 * kDfSplits + sp) * 2 + 0] = m0;
        split_ml[((size_t)jqh0 * kDfSplits + sp) * 2 + 1] = l0;
        split_ml[((size_t)jqh1 * kDfSplits + sp) * 2 + 0] = m1;
        split_ml[((size_t)jqh1 * kDfSplits + sp) * 2 + 1] = l1;
    }
}

// Exact FP32 scalar reference for dflash2_test_attn_compare (Grid = (16), Block = 256)
__global__ void k_df_sliding_attn_ref(const __nv_bfloat16* __restrict__ q_buf,
                                      const __nv_bfloat16* __restrict__ k_buf,
                                      const __nv_bfloat16* __restrict__ v_buf,
                                      const __nv_bfloat16* __restrict__ k_ring_l,
                                      const __nv_bfloat16* __restrict__ v_ring_l,
                                      __nv_bfloat16* __restrict__ out,
                                      int pa) {
    const int qh   = blockIdx.x;
    const int kvh  = qh >> 3;
    const int j    = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int jqh  = j * kDfQHeads + qh;

    const int base_ctx = max(0, pa - (kDfWindow - 1));
    const int ctx_len  = pa - base_ctx;
    const int n_union  = ctx_len + kDfBlock;
    const int q_min    = max(0, pa + j - (kDfWindow - 1));

    const __nv_bfloat16* q_ptr = q_buf + (size_t)jqh * 128;
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    float qv[4], acc[4] = {0, 0, 0, 0};
#pragma unroll
    for (int u = 0; u < 4; ++u) qv[u] = bf16_to_f32(q_ptr[lane * 4 + u]) * kInvSqrt128;
    float m_max = -FLT_MAX, l_sum = 0.0f;

    for (int i = 0; i < n_union; ++i) {
        const bool valid = (i < ctx_len) ? ((base_ctx + i) >= q_min) : ((i - ctx_len) <= j);
        if (!valid) continue;
        const __nv_bfloat16* kp = (i < ctx_len)
            ? (k_ring_l + ((size_t)((base_ctx + i) % kDfRingCap) * kDfKVHeads + kvh) * 128)
            : (k_buf    + ((size_t)(i - ctx_len) * kDfKVHeads + kvh) * 128);
        const __nv_bfloat16* vp = (i < ctx_len)
            ? (v_ring_l + ((size_t)((base_ctx + i) % kDfRingCap) * kDfKVHeads + kvh) * 128)
            : (v_buf    + ((size_t)(i - ctx_len) * kDfKVHeads + kvh) * 128);
        float dot = 0.0f;
#pragma unroll
        for (int u = 0; u < 4; ++u) dot = fmaf(qv[u], bf16_to_f32(kp[lane * 4 + u]), dot);
        dot = warp_reduce_sum(dot);
        float nm = fmaxf(m_max, dot);
        float al = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - nm);
        float p  = __expf(dot - nm);
#pragma unroll
        for (int u = 0; u < 4; ++u) acc[u] = fmaf(p, bf16_to_f32(vp[lane * 4 + u]), acc[u] * al);
        l_sum = fmaf(l_sum, al, p);
        m_max = nm;
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
#pragma unroll
    for (int u = 0; u < 4; ++u) out[(size_t)jqh * 128 + lane * 4 + u] = f32_to_bf16(acc[u] * inv_l);
}

__global__ void k_df_sliding_attn_split2(const float* __restrict__ split_o,  // [8*16, 8, 128]
                                         const float* __restrict__ split_ml, // [8*16, 8, 2]
                                         __nv_bfloat16* __restrict__ out) {  // [8*16, 128]
    const int jqh = blockIdx.x;
    const int d   = threadIdx.x;
    float gm = -FLT_MAX;
#pragma unroll
    for (int sp = 0; sp < kDfSplits; ++sp) {
        gm = fmaxf(gm, split_ml[((size_t)jqh * kDfSplits + sp) * 2 + 0]);
    }
    float gl = 0.0f, ga = 0.0f;
#pragma unroll
    for (int sp = 0; sp < kDfSplits; ++sp) {
        float m = split_ml[((size_t)jqh * kDfSplits + sp) * 2 + 0];
        float l = split_ml[((size_t)jqh * kDfSplits + sp) * 2 + 1];
        if (l > 0.0f) {
            float w = __expf(m - gm);
            gl += l * w;
            ga += split_o[((size_t)jqh * kDfSplits + sp) * 128 + d] * w;
        }
    }
    out[(size_t)jqh * 128 + d] = f32_to_bf16((gl > 0.0f) ? (ga / gl) : 0.0f);
}

__global__ void k_df_silu_mul_u4(__nv_bfloat16* __restrict__ g,
                                 const __nv_bfloat16* __restrict__ u,
                                 int n_u4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_u4) return;
    uint4 gv = reinterpret_cast<uint4*>(g)[i];
    uint4 uv = __ldg(reinterpret_cast<const uint4*>(u) + i);
    __nv_bfloat162* gp = reinterpret_cast<__nv_bfloat162*>(&gv);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 fg = __bfloat1622float2(gp[j]);
        float2 fu = __bfloat1622float2(up[j]);
        gp[j] = __floats2bfloat162_rn(silu_f32(fg.x) * fu.x, silu_f32(fg.y) * fu.y);
    }
    reinterpret_cast<uint4*>(g)[i] = gv;
}

__global__ void k_df_fill_block_ids(int32_t* __restrict__ block_ids,
                                    int32_t anchor,
                                    const StepMeta* __restrict__ d_meta) {
    int i = threadIdx.x;
    if (i < kDfBlock) block_ids[i] = (i == 0) ? (d_meta ? d_meta->anchor_token : anchor) : kDfMaskToken;
}

__global__ void k_df_fill_block_ids_batch(int32_t* __restrict__ block_ids,
                                          int B,
                                          int32_t a0, int32_t a1, int32_t a2, int32_t a3) {
    int i = threadIdx.x;
    if (i >= B * kDfBlock) return;
    int b = i >> 3;
    int j = i & 7;
    int32_t anc = (b == 0) ? a0 : ((b == 1) ? a1 : ((b == 2) ? a2 : a3));
    block_ids[i] = (j == 0) ? anc : kDfMaskToken;
}

// Pack rows 1..7 of each slot's 8-token block from normed[B*8, 2048] -> pred_h[B*7, 2048]
__global__ void k_df_pack_pred_h(const __nv_bfloat16* __restrict__ normed,
                                 __nv_bfloat16* __restrict__ pred_h) {
    const int p_idx = blockIdx.x; // 0 .. B*7-1
    const int b = p_idx / kDfDrafts;
    const int e = p_idx % kDfDrafts;
    const int src_row = b * kDfBlock + 1 + e;
    const uint4* src = reinterpret_cast<const uint4*>(normed + (size_t)src_row * kHidden);
    uint4* dst = reinterpret_cast<uint4*>(pred_h + (size_t)p_idx * kHidden);
    dst[threadIdx.x] = __ldg(src + threadIdx.x);
}

// ============================================================================
// 4. Ultra-Fast Single-Block Rank-256 Top-16 CandidateSelector Sequential Walk!
//    16 warps (512 threads): warp c in 0..15 scores candidate c for slot e = 0..6.
//    16x LESS work than materializing the full [7,16,16] lattice, 100% EXACT same path!
// ============================================================================
__global__ void k_df_selector_walk(const __nv_bfloat16* __restrict__ pred_cb,   // [248320, 256]
                                   const __nv_bfloat16* __restrict__ succ_cb,   // [248320, 256]
                                   const __nv_bfloat16* __restrict__ sel_h,     // [7, 256]
                                   const int32_t* __restrict__ cand_ids,        // [7, 16]
                                   const float* __restrict__ unary_vals,        // [7, 16]
                                   int32_t anchor_token,
                                   bool greedy,
                                   float temperature,
                                   const float* __restrict__ uniforms,          // [7] (if !greedy)
                                   int32_t* __restrict__ draft_out,             // [7]
                                   float* __restrict__ q_rows_out,              // [7, 16]
                                   const StepMeta* __restrict__ d_meta)
{
    const int wid = threadIdx.x >> 5;   // 0..15 -> candidate c
    const int lane = threadIdx.x & 31;  // 0..31 -> 8 dims of rank=256
    const float temp = d_meta ? d_meta->temperature : temperature;

    __shared__ float sm_ah[256];
    __shared__ float sm_scores[16];
    __shared__ int32_t sm_pred_tok;

    if (threadIdx.x == 0) sm_pred_tok = d_meta ? d_meta->anchor_token : anchor_token;
    __syncthreads();

    for (int e = 0; e < kDfDrafts; ++e) {
        const int32_t pred = sm_pred_tok;
        // Compute A[pred] * H[e] into sm_ah[0..255]
        if (threadIdx.x < kDfSelRank) {
            int r = threadIdx.x;
            sm_ah[r] = bf16_to_f32(__ldg(pred_cb + (size_t)pred * kDfSelRank + r))
                     * bf16_to_f32(sel_h[(size_t)e * kDfSelRank + r]);
        }
        __syncthreads();

        // Warp wid scores candidate c = wid: unary[e, c] + dot(sm_ah, B[cand[e, c]])
        const int32_t cid = cand_ids[e * kDfSelTopK + wid];
        const __nv_bfloat16* b_row = succ_cb + (size_t)cid * kDfSelRank;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = lane * 8 + i;
            dot = fmaf(sm_ah[r], bf16_to_f32(__ldg(b_row + r)), dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            sm_scores[wid] = unary_vals[e * kDfSelTopK + wid] + dot;
        }
        __syncthreads();

        // Thread 0 picks next token & writes q_rows_out[e, 0..15]
        if (threadIdx.x == 0) {
            int best_c = 0;
            if (greedy || temp <= 0.0f) {
                float bv = sm_scores[0];
                for (int c = 1; c < kDfSelTopK; ++c) {
                    if (sm_scores[c] > bv) { bv = sm_scores[c]; best_c = c; }
                }
                for (int c = 0; c < kDfSelTopK; ++c) {
                    q_rows_out[e * kDfSelTopK + c] = (c == best_c) ? 1.0f : 0.0f;
                }
            } else {
                float mx = sm_scores[0];
                for (int c = 1; c < kDfSelTopK; ++c) mx = fmaxf(mx, sm_scores[c]);
                float inv_t = 1.0f / temp;
                float probs[kDfSelTopK];
                float sum = 0.0f;
                for (int c = 0; c < kDfSelTopK; ++c) {
                    probs[c] = expf((sm_scores[c] - mx) * inv_t);
                    sum += probs[c];
                }
                float u = uniforms[e];
                float cdf = 0.0f;
                best_c = kDfSelTopK - 1;
                bool picked = false;
                for (int c = 0; c < kDfSelTopK; ++c) {
                    probs[c] /= sum;
                    q_rows_out[e * kDfSelTopK + c] = probs[c];
                    cdf += probs[c];
                    if (!picked && u < cdf) { best_c = c; picked = true; }
                }
            }
            int32_t tok = cand_ids[e * kDfSelTopK + best_c];
            draft_out[e] = tok;
            sm_pred_tok  = tok;
        }
        __syncthreads();
    }
}

// ============================================================================
// 5. Static-CUDA-Graph-Safe Variable-Causal-Block (blk in 2..8) 3D-Grid Batched DFlash2!
// ============================================================================
__global__ void k_df_fill_block_ids_batch_meta(int32_t* __restrict__ block_ids,
                                               const BatchStepMeta* __restrict__ meta,
                                               int B, int blk) {
    const int tot = B * blk;
    for (int i = threadIdx.x; i < tot; i += blockDim.x) {
        int b = i / blk;
        int j = i % blk;
        block_ids[i] = (j == 0) ? meta->anchor_token[b] : kDfMaskToken;
    }
}

__global__ void k_df_qk_norm_rope_batch(__nv_bfloat16* __restrict__ q_buf,
                                        __nv_bfloat16* __restrict__ k_buf,
                                        const __nv_bfloat16* __restrict__ w_qnorm,
                                        const __nv_bfloat16* __restrict__ w_knorm,
                                        const BatchStepMeta* __restrict__ meta,
                                        int blk) {
    const int t  = blockIdx.x; // 0..blk-1
    const int h  = blockIdx.y; // 0..15 Q, 16..17 K
    const int b  = blockIdx.z; // 0..B-1
    const int d  = threadIdx.x;
    const int pa = meta->pos_start[b];
    const bool is_k = (h >= kDfQHeads);
    __nv_bfloat16* ptr = is_k
        ? (k_buf + (((size_t)b * blk + t) * kDfKVHeads + (h - kDfQHeads)) * 128)
        : (q_buf + (((size_t)b * blk + t) * kDfQHeads  + h) * 128);
    const __nv_bfloat16* wn = is_k ? w_knorm : w_qnorm;

    float v = bf16_to_f32(ptr[d]);
    __shared__ float sm[128], sm_red[4];
    float ss = warp_reduce_sum(v * v);
    int lane = d & 31, wid = d >> 5;
    if (lane == 0) sm_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = warp_reduce_sum((lane < 4) ? sm_red[lane] : 0.0f);
        if (lane == 0) sm_red[0] = rsqrtf(s / 128.0f + kRmsEps);
    }
    __syncthreads();
    sm[d] = v * sm_red[0] * bf16_to_f32(__ldg(wn + d));
    __syncthreads();
    if (d < 64) {
        float x0 = sm[d], x1 = sm[d + 64];
        apply_rope128_pair(x0, x1, pa + t, d);
        ptr[d]      = f32_to_bf16(x0);
        ptr[d + 64] = f32_to_bf16(x1);
    }
}

__global__ void k_df_sliding_attn_mma_split1_batch(const __nv_bfloat16* __restrict__ q_buf,
                                                   const __nv_bfloat16* __restrict__ k_buf,
                                                   const __nv_bfloat16* __restrict__ v_buf,
                                                   const BatchStepMeta* __restrict__ meta,
                                                   int layer_l,
                                                   float* __restrict__ split_o,
                                                   float* __restrict__ split_ml,
                                                   int blk) {
    constexpr int kTile = 16;
    constexpr int kKS   = 136;
    constexpr int kVtS  = 18;
    const int sp   = blockIdx.x;
    const int kvh  = blockIdx.y;
    const int b    = blockIdx.z;
    const int wid  = threadIdx.x >> 5; // 0..7 -> token j
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    const int pa = meta->pos_start[b];
    const size_t layer_stride = (size_t)kDfRingCap * kDfKVHeads * kDfHeadDim;
    const __nv_bfloat16* k_ring_l = meta->df_ring[b].k_ring + (size_t)layer_l * layer_stride;
    const __nv_bfloat16* v_ring_l = meta->df_ring[b].v_ring + (size_t)layer_l * layer_stride;
    const __nv_bfloat16* q_b = q_buf + (size_t)b * blk * kDfQDim;
    const __nv_bfloat16* k_b = k_buf + (size_t)b * blk * kDfKVDim;
    const __nv_bfloat16* v_b = v_buf + (size_t)b * blk * kDfKVDim;
    float* split_o_b  = split_o  + (size_t)b * blk * kDfQHeads * kDfSplits * 128;
    float* split_ml_b = split_ml + (size_t)b * blk * kDfQHeads * kDfSplits * 2;

    const int base_ctx = max(0, pa - (kDfWindow - 1));
    const int ctx_len  = pa - base_ctx;
    const int n_union  = ctx_len + blk;
    const int chunk    = (n_union + kDfSplits - 1) / kDfSplits;
    const int i_beg    = sp * chunk;
    const int i_end    = min(n_union, i_beg + chunk);

    if (i_beg >= i_end) {
        if (wid < blk && lane < 8) {
            const int jqh = wid * kDfQHeads + kvh * 8 + lane;
            split_ml_b[((size_t)jqh * kDfSplits + sp) * 2 + 0] = -FLT_MAX;
            split_ml_b[((size_t)jqh * kDfSplits + sp) * 2 + 1] = 0.0f;
        }
        return;
    }

    __shared__ __half  sm_q[8][8][kKS];
    __shared__ __half  sm_k[kTile][kKS];
    __shared__ __half  sm_vt[128][kVtS];
    __shared__ __half  sm_p[8][8][kVtS];
    __shared__ uint8_t sm_mask[kTile];

    constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (int idx = threadIdx.x; idx < blk * 8 * 64; idx += 256) {
        int j = idx >> 9, q = (idx >> 6) & 7, d2 = (idx & 63) * 2, qh = kvh * 8 + q;
        const __nv_bfloat162 q2 = *reinterpret_cast<const __nv_bfloat162*>(q_b + ((size_t)j * kDfQHeads + qh) * 128 + d2);
        float2 qf = __bfloat1622float2(q2);
        qf.x = fminf(fmaxf(qf.x * kInvSqrt128, -65000.0f), 65000.0f);
        qf.y = fminf(fmaxf(qf.y * kInvSqrt128, -65000.0f), 65000.0f);
        *reinterpret_cast<__half2*>(&sm_q[j][q][d2]) = __float22half2_rn(qf);
    }
    __syncthreads();

    float m0 = -FLT_MAX, m1 = -FLT_MAX, l0 = 0.0f, l1 = 0.0f;
    float acc[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[r][k] = 0.0f;
    }

    const int b_ld = threadIdx.x >> 4;
    const int c_u4 = threadIdx.x & 15;
    const int d0   = c_u4 * 8;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const __half z_h = __float2half(0.0f);
    const uint8_t j_bit = (uint8_t)(1u << wid);
    const uint8_t blk_mask = (uint8_t)((1u << blk) - 1u);

    for (int i0 = i_beg; i0 < i_end; i0 += kTile) {
        const int nb = min(kTile, i_end - i0);
        if (b_ld < nb) {
            const int i = i0 + b_ld;
            const __nv_bfloat16* kp;
            const __nv_bfloat16* vp;
            uint8_t mask;
            if (i < ctx_len) {
                const int pos_i = base_ctx + i;
                const int rp = pos_i % kDfRingCap;
                kp = k_ring_l + ((size_t)rp * kDfKVHeads + kvh) * 128;
                vp = v_ring_l + ((size_t)rp * kDfKVHeads + kvh) * 128;
                const int max_j = min(blk - 1, pos_i + (kDfWindow - 1) - pa);
                mask = (max_j >= 0) ? (uint8_t)((1u << (max_j + 1)) - 1u) : 0u;
            } else {
                const int bj = i - ctx_len;
                kp = k_b + ((size_t)bj * kDfKVHeads + kvh) * 128;
                vp = v_b + ((size_t)bj * kDfKVHeads + kvh) * 128;
                mask = (uint8_t)(blk_mask & ~((1u << bj) - 1u));
            }
            if (c_u4 == 0) sm_mask[b_ld] = mask;
            uint4 kh = bf16x8_to_f16x8_clamped(__ldg(reinterpret_cast<const uint4*>(kp) + c_u4));
            uint4 vh = bf16x8_to_f16x8_clamped(__ldg(reinterpret_cast<const uint4*>(vp) + c_u4));
            *reinterpret_cast<uint4*>(&sm_k[b_ld][d0]) = kh;
            const __half* vp_h = reinterpret_cast<const __half*>(&vh);
#pragma unroll
            for (int u = 0; u < 8; ++u) sm_vt[d0 + u][b_ld] = vp_h[u];
        } else {
            if (c_u4 == 0) sm_mask[b_ld] = 0u;
            *reinterpret_cast<uint4*>(&sm_k[b_ld][d0]) = z4;
#pragma unroll
            for (int u = 0; u < 8; ++u) sm_vt[d0 + u][b_ld] = z_h;
        }
        __syncthreads();

        if (wid < blk) {
            const bool ok0 = (gid < nb) && ((sm_mask[gid] & j_bit) != 0u);
            const bool ok1 = ((gid + 8) < nb) && ((sm_mask[gid + 8] & j_bit) != 0u);
            if (__ballot_sync(0xFFFFFFFFu, ok0 || ok1) != 0u) {
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int ki = 0; ki < 8; ++ki) {
                    const int c0 = ki * 16 + tid * 2, c8 = c0 + 8;
                    uint32_t a[4] = {
                        *reinterpret_cast<const uint32_t*>(&sm_k[gid    ][c0]),
                        *reinterpret_cast<const uint32_t*>(&sm_k[gid + 8][c0]),
                        *reinterpret_cast<const uint32_t*>(&sm_k[gid    ][c8]),
                        *reinterpret_cast<const uint32_t*>(&sm_k[gid + 8][c8])
                    };
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm_q[wid][gid][c0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm_q[wid][gid][c8]);
                    mma_f16_m16n8k16(s, a, b0, b1);
                }
                if (!ok0) { s[0] = -FLT_MAX; s[1] = -FLT_MAX; }
                if (!ok1) { s[2] = -FLT_MAX; s[3] = -FLT_MAX; }

                float tm0 = fmaxf(s[0], s[2]), tm1 = fmaxf(s[1], s[3]);
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 16));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 8));
                tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 4));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 16));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 8));
                tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 4));

                const float new_m0 = fmaxf(m0, tm0), new_m1 = fmaxf(m1, tm1);
                const float al0 = (m0 == -FLT_MAX) ? 0.0f : __expf(m0 - new_m0);
                const float al1 = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - new_m1);

                const float p0 = (ok0 && new_m0 != -FLT_MAX) ? __expf(s[0] - new_m0) : 0.0f;
                const float p1 = (ok0 && new_m1 != -FLT_MAX) ? __expf(s[1] - new_m1) : 0.0f;
                const float p2 = (ok1 && new_m0 != -FLT_MAX) ? __expf(s[2] - new_m0) : 0.0f;
                const float p3 = (ok1 && new_m1 != -FLT_MAX) ? __expf(s[3] - new_m1) : 0.0f;

                float tl0 = p0 + p2, tl1 = p1 + p3;
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 16);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 8);
                tl0 += __shfl_xor_sync(0xFFFFFFFFu, tl0, 4);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 16);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 8);
                tl1 += __shfl_xor_sync(0xFFFFFFFFu, tl1, 4);

                l0 = fmaf(l0, al0, tl0); m0 = new_m0;
                l1 = fmaf(l1, al1, tl1); m1 = new_m1;

                sm_p[wid][tid * 2 + 0][gid    ] = __float2half_rn(p0);
                sm_p[wid][tid * 2 + 1][gid    ] = __float2half_rn(p1);
                sm_p[wid][tid * 2 + 0][gid + 8] = __float2half_rn(p2);
                sm_p[wid][tid * 2 + 1][gid + 8] = __float2half_rn(p3);
                __syncwarp(0xFFFFFFFFu);

                const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&sm_p[wid][gid][tid * 2 + 0]);
                const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&sm_p[wid][gid][tid * 2 + 8]);
#pragma unroll
                for (int dv_t = 0; dv_t < 8; ++dv_t) {
                    acc[dv_t][0] *= al0; acc[dv_t][1] *= al1; acc[dv_t][2] *= al0; acc[dv_t][3] *= al1;
                    const int dv0 = dv_t * 16 + gid, dv1 = dv0 + 8;
                    uint32_t va[4] = {
                        *reinterpret_cast<const uint32_t*>(&sm_vt[dv0][tid * 2 + 0]),
                        *reinterpret_cast<const uint32_t*>(&sm_vt[dv1][tid * 2 + 0]),
                        *reinterpret_cast<const uint32_t*>(&sm_vt[dv0][tid * 2 + 8]),
                        *reinterpret_cast<const uint32_t*>(&sm_vt[dv1][tid * 2 + 8])
                    };
                    mma_f16_m16n8k16(acc[dv_t], va, pb0, pb1);
                }
            }
        }
        __syncthreads();
    }

    if (wid < blk) {
        const int jqh0 = wid * kDfQHeads + kvh * 8 + tid * 2 + 0, jqh1 = jqh0 + 1;
        float* so0 = split_o_b + ((size_t)jqh0 * kDfSplits + sp) * 128;
        float* so1 = split_o_b + ((size_t)jqh1 * kDfSplits + sp) * 128;
#pragma unroll
        for (int dv_t = 0; dv_t < 8; ++dv_t) {
            const int dv0 = dv_t * 16 + gid, dv1 = dv0 + 8;
            so0[dv0] = acc[dv_t][0]; so1[dv0] = acc[dv_t][1];
            so0[dv1] = acc[dv_t][2]; so1[dv1] = acc[dv_t][3];
        }
        if (gid == 0) {
            split_ml_b[((size_t)jqh0 * kDfSplits + sp) * 2 + 0] = m0;
            split_ml_b[((size_t)jqh0 * kDfSplits + sp) * 2 + 1] = l0;
            split_ml_b[((size_t)jqh1 * kDfSplits + sp) * 2 + 0] = m1;
            split_ml_b[((size_t)jqh1 * kDfSplits + sp) * 2 + 1] = l1;
        }
    }
}

__global__ void k_df_pack_pred_h_blk(const __nv_bfloat16* __restrict__ normed,
                                     __nv_bfloat16* __restrict__ pred_h,
                                     int blk) {
    const int p_idx = blockIdx.x;
    const int n_drafts = blk - 1;
    const int b = p_idx / n_drafts;
    const int e = p_idx % n_drafts;
    const int src_row = b * blk + 1 + e;
    const uint4* src = reinterpret_cast<const uint4*>(normed + (size_t)src_row * kHidden);
    uint4* dst = reinterpret_cast<uint4*>(pred_h + (size_t)p_idx * kHidden);
    dst[threadIdx.x] = __ldg(src + threadIdx.x);
}

// Parallel B-CTA CandidateSelector Walk (runs ALL B slots simultaneously on B SMs!)
// Writes drafts to contiguous draft_out[B * n_drafts] AND persists per-slot cand_ids/q_rows directly into
// meta->slot_cand[b] & meta->slot_qrows[b] on GPU (ZERO host round-trip for stochastic verify!).
__global__ void k_df_selector_walk_batch(const __nv_bfloat16* __restrict__ pred_cb,
                                         const __nv_bfloat16* __restrict__ succ_cb,
                                         const __nv_bfloat16* __restrict__ sel_h,
                                         const int32_t* __restrict__ cand_ids,
                                         const float* __restrict__ unary_vals,
                                         const BatchStepMeta* __restrict__ meta,
                                         int32_t* __restrict__ draft_out,
                                         int n_drafts) {
    const int b    = blockIdx.x;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const bool greedy = (meta->greedy[b] != 0) || (meta->temperature[b] <= 0.0f);
    const float temp  = meta->temperature[b];
    const size_t p_off = (size_t)b * n_drafts;

    const __nv_bfloat16* my_sel_h = sel_h      + p_off * kDfSelRank;
    const int32_t*       my_cand  = cand_ids   + p_off * kDfSelTopK;
    const float*         my_unary = unary_vals + p_off * kDfSelTopK;
    int32_t* my_draft   = draft_out + p_off;
    int32_t* slot_cand  = meta->slot_cand[b];
    float*   slot_qrows = meta->slot_qrows[b];

    __shared__ float sm_ah[256];
    __shared__ float sm_scores[16];
    __shared__ int32_t sm_pred_tok;

    if (threadIdx.x == 0) sm_pred_tok = meta->anchor_token[b];
    // Copy top-16 candidate IDs directly into persistent slot_cand[b] in parallel (zero host copy!)
    if (slot_cand && threadIdx.x < n_drafts * kDfSelTopK) {
        slot_cand[threadIdx.x] = my_cand[threadIdx.x];
    }
    __syncthreads();

    for (int e = 0; e < n_drafts; ++e) {
        const int32_t pred = sm_pred_tok;
        if (threadIdx.x < kDfSelRank) {
            int r = threadIdx.x;
            sm_ah[r] = bf16_to_f32(__ldg(pred_cb + (size_t)pred * kDfSelRank + r))
                     * bf16_to_f32(my_sel_h[(size_t)e * kDfSelRank + r]);
        }
        __syncthreads();

        const int32_t cid = my_cand[e * kDfSelTopK + wid];
        const __nv_bfloat16* b_row = succ_cb + (size_t)cid * kDfSelRank;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = lane * 8 + i;
            dot = fmaf(sm_ah[r], bf16_to_f32(__ldg(b_row + r)), dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) sm_scores[wid] = my_unary[e * kDfSelTopK + wid] + dot;
        __syncthreads();

        if (threadIdx.x == 0) {
            int best_c = 0;
            if (greedy) {
                float bv = sm_scores[0];
                for (int c = 1; c < kDfSelTopK; ++c) {
                    if (sm_scores[c] > bv) { bv = sm_scores[c]; best_c = c; }
                }
                if (slot_qrows) {
                    for (int c = 0; c < kDfSelTopK; ++c) slot_qrows[e * kDfSelTopK + c] = (c == best_c) ? 1.0f : 0.0f;
                }
            } else {
                float mx = sm_scores[0];
                for (int c = 1; c < kDfSelTopK; ++c) mx = fmaxf(mx, sm_scores[c]);
                float inv_t = 1.0f / temp;
                float probs[kDfSelTopK];
                float sum = 0.0f;
                for (int c = 0; c < kDfSelTopK; ++c) {
                    probs[c] = expf((sm_scores[c] - mx) * inv_t);
                    sum += probs[c];
                }
                float u = meta->df_u[b][e];
                float cdf = 0.0f;
                best_c = kDfSelTopK - 1;
                bool picked = false;
                for (int c = 0; c < kDfSelTopK; ++c) {
                    probs[c] /= sum;
                    if (slot_qrows) slot_qrows[e * kDfSelTopK + c] = probs[c];
                    cdf += probs[c];
                    if (!picked && u < cdf) { best_c = c; picked = true; }
                }
            }
            int32_t tok = my_cand[e * kDfSelTopK + best_c];
            my_draft[e] = tok;
            sm_pred_tok = tok;
        }
        __syncthreads();
    }
}

// Parallel B-CTA Best-First Pairwise-DDTree Builder (Grid = B, Block = 512 = 16 warps, ~2.6 KiB SMEM!)
// Combines DDTree's optimal prefix-closed best-first search with DFlash2's trained rank-256 pairwise
// CandidateSelector (or pure factorized marginals when use_pairwise == false) in < 15 us on GPU!
__global__ void k_df_ddtree_build_batch(const __nv_bfloat16* __restrict__ pred_cb,
                                        const __nv_bfloat16* __restrict__ succ_cb,
                                        const __nv_bfloat16* __restrict__ sel_h,
                                        const int32_t* __restrict__ cand_ids,
                                        const float* __restrict__ unary_vals,
                                        const BatchStepMeta* __restrict__ meta,
                                        DfTreePack* __restrict__ tree_out,
                                        int n_drafts,
                                        int tree_N,
                                        bool use_pairwise,
                                        float greedy_tree_temp) {
    const int b    = blockIdx.x;
    const int wid  = threadIdx.x >> 5; // 0..15 -> candidate index
    const int lane = threadIdx.x & 31;
    const bool greedy = (meta->greedy[b] != 0) || (meta->temperature[b] <= 0.0f);
    const size_t p_off = (size_t)b * n_drafts;

    const __nv_bfloat16* my_sel_h = sel_h      + p_off * kDfSelRank;
    const int32_t*       my_cand  = cand_ids   + p_off * kDfSelTopK;
    const float*         my_unary = unary_vals + p_off * kDfSelTopK;

    __shared__ float    sm_ah[kDfSelRank];
    __shared__ float    sm_scores[kDfSelTopK];
    __shared__ float    sm_child_logp[kMaxTreeNodes][kDfSelTopK];
    __shared__ uint8_t  sm_child_cidx[kMaxTreeNodes][kDfSelTopK];
    __shared__ uint8_t  sm_next_r[kMaxTreeNodes];
    __shared__ int32_t  sm_tok[kMaxTreeNodes];
    __shared__ int8_t   sm_parent[kMaxTreeNodes];
    __shared__ uint8_t  sm_depth[kMaxTreeNodes];
    __shared__ float    sm_logp[kMaxTreeNodes];
    __shared__ int32_t  sm_expand_tok;
    __shared__ int      sm_expand_e;
    __shared__ int      sm_expand_u;

    if (threadIdx.x == 0) {
        sm_tok[0]     = meta->anchor_token[b];
        sm_parent[0]  = -1;
        sm_depth[0]   = 0;
        sm_logp[0]    = 0.0f;
        sm_next_r[0]  = 0;
        sm_expand_u   = 0;
        sm_expand_e   = (tree_N > 1 && n_drafts > 0) ? 0 : -1;
        sm_expand_tok = sm_tok[0];
    }
    __syncthreads();

    for (int m = 0; m < tree_N; ++m) {
        if (m > 0) {
            if (threadIdx.x == 0) {
                int best_u = 0;
                float best_sc = -FLT_MAX;
                for (int u = 0; u < m; ++u) {
                    const int d_u = (int)sm_depth[u];
                    const int r_u = (int)sm_next_r[u];
                    if (d_u < n_drafts && r_u < kDfSelTopK) {
                        const float sc = sm_logp[u] + sm_child_logp[u][r_u];
                        if (sc > best_sc) {
                            best_sc = sc;
                            best_u  = u;
                        }
                    }
                }
                const int r_u   = (int)sm_next_r[best_u];
                const int d_new = (int)sm_depth[best_u] + 1;
                const int cidx  = (int)sm_child_cidx[best_u][r_u];
                const int32_t tok_new = my_cand[(d_new - 1) * kDfSelTopK + cidx];
                sm_tok[m]         = tok_new;
                sm_parent[m]      = (int8_t)best_u;
                sm_depth[m]       = (uint8_t)d_new;
                sm_logp[m]        = best_sc;
                sm_next_r[best_u] = (uint8_t)(r_u + 1);
                sm_next_r[m]      = 0;
                sm_expand_u       = m;
                sm_expand_e       = (m + 1 < tree_N && d_new < n_drafts) ? d_new : -1;
                sm_expand_tok     = tok_new;
            }
            __syncthreads();
        }

        const int e = sm_expand_e;
        if (e >= 0) {
            if (use_pairwise) {
                const int32_t pred = sm_expand_tok;
                if (threadIdx.x < kDfSelRank) {
                    const int r = threadIdx.x;
                    sm_ah[r] = bf16_to_f32(__ldg(pred_cb + (size_t)pred * kDfSelRank + r))
                             * bf16_to_f32(my_sel_h[(size_t)e * kDfSelRank + r]);
                }
                __syncthreads();

                const int32_t cid = my_cand[e * kDfSelTopK + wid];
                const __nv_bfloat16* b_row = succ_cb + (size_t)cid * kDfSelRank;
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = lane * 8 + i;
                    dot = fmaf(sm_ah[r], bf16_to_f32(__ldg(b_row + r)), dot);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0) sm_scores[wid] = my_unary[e * kDfSelTopK + wid] + dot;
            } else {
                if (lane == 0) sm_scores[wid] = my_unary[e * kDfSelTopK + wid];
            }
            __syncthreads();

            if (threadIdx.x == 0) {
                const int u = sm_expand_u;
                const float T_eff = fmaxf(greedy ? greedy_tree_temp : meta->temperature[b], 0.05f);
                const float inv_t = 1.0f / T_eff;
                float mx = sm_scores[0];
                for (int c = 1; c < kDfSelTopK; ++c) mx = fmaxf(mx, sm_scores[c]);
                float sum_e = 0.0f;
                float scaled[kDfSelTopK];
                for (int c = 0; c < kDfSelTopK; ++c) {
                    scaled[c] = (sm_scores[c] - mx) * inv_t;
                    sum_e += expf(scaled[c]);
                }
                const float lse = logf(fmaxf(sum_e, 1e-30f));
                float   lp[kDfSelTopK];
                uint8_t ci[kDfSelTopK];
                for (int c = 0; c < kDfSelTopK; ++c) {
                    lp[c] = scaled[c] - lse;
                    ci[c] = (uint8_t)c;
                }
                // Descending insertion sort over 16 candidates
                for (int i = 1; i < kDfSelTopK; ++i) {
                    const float   kv = lp[i];
                    const uint8_t ki = ci[i];
                    int j = i - 1;
                    while (j >= 0 && lp[j] < kv) {
                        lp[j + 1] = lp[j];
                        ci[j + 1] = ci[j];
                        --j;
                    }
                    lp[j + 1] = kv;
                    ci[j + 1] = ki;
                }
                for (int c = 0; c < kDfSelTopK; ++c) {
                    sm_child_logp[u][c] = lp[c];
                    sm_child_cidx[u][c] = ci[c];
                }
            }
            __syncthreads();
        }
    }

    if (threadIdx.x < tree_N) {
        tree_out[b].tok[threadIdx.x]    = sm_tok[threadIdx.x];
        tree_out[b].parent[threadIdx.x] = sm_parent[threadIdx.x];
        tree_out[b].depth[threadIdx.x]  = sm_depth[threadIdx.x];
    }
}

} // namespace

void dflash2_materialize_ctx_kv(cublasHandle_t cublas,
                                const DFlash2Weights& df,
                                DFlash2KvRing& ring,
                                DFlash2Workspace& ws,
                                const __nv_bfloat16* aux_concat,
                                __nv_bfloat16* fp8_scratch,
                                int pos_start,
                                int n_tok,
                                cudaStream_t stream) {
    if (!df.loaded || n_tok <= 0) return;

    // Project concatenated target hidden states [n_tok, 10240] -> [n_tok, 2048] + hidden_norm (plain RMSNorm)
    dense_linear(cublas, df.fc, aux_concat, ws.ctx_proj, n_tok, fp8_scratch, stream, false);
    rmsnorm_plain_bf16(ws.ctx_proj, df.hidden_norm, ws.ctx_proj, n_tok, kHidden, stream);

    const size_t layer_stride = (size_t)kDfRingCap * kDfKVHeads * kDfHeadDim;
    for (int l = 0; l < kDfLayers; ++l) {
        const DFlash2LayerWeights& dl = df.layers[l];
        dense_linear(cublas, dl.k_proj, ws.ctx_proj, ws.ctx_k, n_tok, fp8_scratch, stream, false);
        dense_linear(cublas, dl.v_proj, ws.ctx_proj, ws.ctx_v, n_tok, fp8_scratch, stream, false);
        dim3 g(n_tok, kDfKVHeads);
        k_df_ctx_kv_store<<<g, 128, 0, stream>>>(
            ws.ctx_k, ws.ctx_v, dl.k_norm,
            ring.k_ring + (size_t)l * layer_stride,
            ring.v_ring + (size_t)l * layer_stride,
            pos_start);
    }
    ring.ctx_len = pos_start + n_tok;
}

void dflash2_materialize_ctx_kv_batch(cublasHandle_t cublas,
                                      const DFlash2Weights& df,
                                      DFlash2KvRing* const* rings,
                                      DFlash2Workspace& ws,
                                      __nv_bfloat16* aux_concat_base,
                                      __nv_bfloat16* fp8_scratch,
                                      int B,
                                      int verify_blk,
                                      const int* h_bidx,
                                      const int* h_pos_starts,
                                      const int* h_n_toks,
                                      cudaStream_t stream,
                                      const uint8_t h_commit_paths[][kDfBlock]) {
    if (!df.loaded || B <= 0) return;
    if (B == 1 && !h_commit_paths) {
        dflash2_materialize_ctx_kv(
            cublas, df, *rings[0], ws,
            aux_concat_base + (size_t)h_bidx[0] * verify_blk * kDfNumTaps * kHidden,
            fp8_scratch, h_pos_starts[0], h_n_toks[0], stream);
        return;
    }

    constexpr size_t kAuxRowElems = (size_t)kDfNumTaps * kHidden; // 10240 BF16
    __nv_bfloat16* packed_aux = aux_concat_base + (size_t)kMaxVerifyToks * kAuxRowElems;
    int off_tok[kMaxSlots] = {};
    int total_tok = 0;
    // Contiguous fast path (e.g. BLK1 when all active slots have n=1 & bidx[i]=i): ZERO D2D copies!
    bool contiguous_direct = (!h_commit_paths && verify_blk == 1);
    for (int i = 0; i < B; ++i) {
        off_tok[i] = total_tok;
        const int n = h_n_toks[i];
        if (n != 1 || h_bidx[i] != i) contiguous_direct = false;
        if (n > 0) total_tok += n;
    }
    if (total_tok <= 0) return;

    const __nv_bfloat16* src_aux = aux_concat_base;
    if (!contiguous_direct) {
        for (int i = 0; i < B; ++i) {
            const int n = h_n_toks[i];
            if (n <= 0) continue;
            if (h_commit_paths) {
                for (int k = 0; k < n; ++k) {
                    const int src_row = h_bidx[i] * verify_blk + (int)h_commit_paths[i][k];
                    CUDA_CHECK(cudaMemcpyAsync(
                        packed_aux + (size_t)(off_tok[i] + k) * kAuxRowElems,
                        aux_concat_base + (size_t)src_row * kAuxRowElems,
                        kAuxRowElems * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, stream));
                }
            } else {
                CUDA_CHECK(cudaMemcpyAsync(
                    packed_aux + (size_t)off_tok[i] * kAuxRowElems,
                    aux_concat_base + (size_t)h_bidx[i] * verify_blk * kAuxRowElems,
                    (size_t)n * kAuxRowElems * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, stream));
            }
        }
        src_aux = packed_aux;
    }

    // 1 SINGLE df.fc (21 MiB FP8) + hidden_norm + 5x fused (k_proj+v_proj + batched kv_store) across ALL B slots!
    dense_linear(cublas, df.fc, src_aux, ws.ctx_proj, total_tok, fp8_scratch, stream, false);
    rmsnorm_plain_bf16(ws.ctx_proj, df.hidden_norm, ws.ctx_proj, total_tok, kHidden, stream);

    const size_t layer_stride = (size_t)kDfRingCap * kDfKVHeads * kDfHeadDim;
    for (int l = 0; l < kDfLayers; ++l) {
        const DFlash2LayerWeights& dl = df.layers[l];
        if (!dense_linear_2way_smallm(dl.k_proj, ws.ctx_k, dl.v_proj, ws.ctx_v, ws.ctx_proj, total_tok, stream)) {
            dense_linear(cublas, dl.k_proj, ws.ctx_proj, ws.ctx_k, total_tok, fp8_scratch, stream, false);
            dense_linear(cublas, dl.v_proj, ws.ctx_proj, ws.ctx_v, total_tok, fp8_scratch, stream, false);
        }
        DfCtxStoreDesc desc{};
        desc.B = B;
        for (int i = 0; i < B; ++i) {
            desc.k_ring[i]    = rings[i]->k_ring + (size_t)l * layer_stride;
            desc.v_ring[i]    = rings[i]->v_ring + (size_t)l * layer_stride;
            desc.pos_start[i] = h_pos_starts[i];
            desc.tok_off[i]   = off_tok[i];
            desc.n_tok[i]     = h_n_toks[i];
        }
        dim3 g(total_tok, kDfKVHeads);
        k_df_ctx_kv_store_batch<<<g, 128, 0, stream>>>(ws.ctx_k, ws.ctx_v, dl.k_norm, desc);
    }
    for (int i = 0; i < B; ++i) {
        rings[i]->ctx_len = h_pos_starts[i] + h_n_toks[i];
    }
}

void dflash2_draft_block(cublasHandle_t cublas,
                         const DFlash2Weights& df,
                         const __nv_bfloat16* target_embed,
                         const DenseMat& target_lm_head,
                         const DFlash2KvRing& ring,
                         DFlash2Workspace& ws,
                         __nv_bfloat16* fp8_scratch,
                         int32_t anchor_token,
                         int pos_anchor,
                         bool greedy,
                         float temperature,
                         const float h_uniforms[kDfDrafts],
                         cudaStream_t stream,
                         const StepMeta* d_meta) {
    if (!df.loaded) return;

    // 1) Build block_ids = [anchor, MASK*7] and embed with target embed_tokens -> residual [8, 2048]
    k_df_fill_block_ids<<<1, 32, 0, stream>>>(ws.block_ids, anchor_token, d_meta);
    embed_lookup_bf16(target_embed, ws.block_ids, ws.residual, kDfBlock, false, stream);

    const size_t layer_stride = (size_t)kDfRingCap * kDfKVHeads * kDfHeadDim;

    // 2) 5 Causal Sliding-Window DFlash2 Layers (fused conv+add+rmsnorm + fused FP8 gate+up+silu!)
    rmsnorm_plain_bf16(ws.residual, df.layers[0].input_norm, ws.normed, kDfBlock, kHidden, stream);
    for (int l = 0; l < kDfLayers; ++l) {
        const DFlash2LayerWeights& dl = df.layers[l];

        // Attention sublayer (ws.normed already computed by layer0 norm or prev layer fused conv+add+norm!)
        bf16_linear(cublas, dl.attn_conv_proj, ws.normed, ws.conv_coeff, kDfBlock, kDfConvProjDim, kHidden, stream, false);
        k_df_grouped_conv_u4<<<kDfBlock, 256, 0, stream>>>(ws.normed, ws.conv_coeff, dl.attn_conv_base, ws.conv_in, 0);

        if (!dense_linear_3way_smallm(dl.q_proj, ws.q_buf, dl.k_proj, ws.k_buf, dl.v_proj, ws.v_buf,
                                      ws.conv_in, kDfBlock, stream)) {
            dense_linear(cublas, dl.q_proj, ws.conv_in, ws.q_buf, kDfBlock, fp8_scratch, stream, false);
            dense_linear(cublas, dl.k_proj, ws.conv_in, ws.k_buf, kDfBlock, fp8_scratch, stream, false);
            dense_linear(cublas, dl.v_proj, ws.conv_in, ws.v_buf, kDfBlock, fp8_scratch, stream, false);
        }

        dim3 g_qk(kDfBlock, kDfQHeads + kDfKVHeads);
        k_df_qk_norm_rope<<<g_qk, 128, 0, stream>>>(ws.q_buf, ws.k_buf, dl.q_norm, dl.k_norm, pos_anchor, d_meta);

        dim3 g_att(kDfSplits, kDfKVHeads); // 14 x 2 = 28 CTAs (exact 2 waves on 14 SMs, 8x less KV reads!)
        k_df_sliding_attn_mma_split1<<<g_att, 256, 0, stream>>>(
            ws.q_buf, ws.k_buf, ws.v_buf,
            ring.k_ring + (size_t)l * layer_stride,
            ring.v_ring + (size_t)l * layer_stride,
            ws.split_o, ws.split_ml, pos_anchor, d_meta);
        k_df_sliding_attn_split2<<<kDfBlock * kDfQHeads, 128, 0, stream>>>(
            ws.split_o, ws.split_ml, ws.attn_out);

        dense_linear(cublas, dl.o_proj, ws.attn_out, ws.proj_out, kDfBlock, fp8_scratch, stream, false);
        k_df_grouped_conv_add_norm_u4<<<kDfBlock, 256, 0, stream>>>(
            ws.proj_out, ws.conv_coeff, dl.attn_conv_base, ws.residual, dl.post_attn_norm, ws.normed);

        // MLP sublayer
        bf16_linear(cublas, dl.mlp_conv_proj, ws.normed, ws.conv_coeff, kDfBlock, kDfConvProjDim, kHidden, stream, false);
        k_df_grouped_conv_u4<<<kDfBlock, 256, 0, stream>>>(ws.normed, ws.conv_coeff, dl.mlp_conv_base, ws.conv_in, 0);

        if (!dense_linear_silu_gate_up_smallm(dl.gate_proj, dl.up_proj, ws.conv_in, ws.mlp_gate, kDfBlock, stream)) {
            dense_linear(cublas, dl.gate_proj, ws.conv_in, ws.mlp_gate, kDfBlock, fp8_scratch, stream, false);
            dense_linear(cublas, dl.up_proj,   ws.conv_in, ws.mlp_up,   kDfBlock, fp8_scratch, stream, false);
            int n_mlp_u4 = (kDfBlock * kDfFF) >> 3;
            k_df_silu_mul_u4<<<(n_mlp_u4 + 255) / 256, 256, 0, stream>>>(ws.mlp_gate, ws.mlp_up, n_mlp_u4);
        }
        dense_linear(cublas, dl.down_proj, ws.mlp_gate, ws.proj_out, kDfBlock, fp8_scratch, stream, false);
        const __nv_bfloat16* next_nw = (l + 1 < kDfLayers) ? df.layers[l + 1].input_norm : df.norm;
        k_df_grouped_conv_add_norm_u4<<<kDfBlock, 256, 0, stream>>>(
            ws.proj_out, ws.conv_coeff, dl.mlp_conv_base, ws.residual, next_nw, ws.normed);
    }

    // 3) Final norm already computed by layer 4's fused conv+add+norm -> slice rows [1..7]!
    const __nv_bfloat16* pred_h = ws.normed + kHidden; // [7, 2048]

    // 4) Target lm_head -> global top-16 candidates + unary logits
    lm_head_f32(cublas, target_lm_head, pred_h, ws.logits_f32, kDfDrafts, fp8_scratch, stream);
    topk_rows_f32(ws.logits_f32, ws.cand_ids, ws.unary_vals, ws.topk_tmp_v, ws.topk_tmp_i,
                  kDfDrafts, kVocab, kDfSelTopK, stream);

    // 5) CandidateSelector hidden projection + single-block sequential walk
    bf16_linear(cublas, df.sel_hidden_proj, pred_h, ws.sel_h, kDfDrafts, kDfSelRank, kHidden, stream, false);
    if (!greedy && h_uniforms && !d_meta) {
        CUDA_CHECK(cudaMemcpyAsync(ws.uniforms, h_uniforms, kDfDrafts * sizeof(float), cudaMemcpyHostToDevice, stream));
    }
    k_df_selector_walk<<<1, 512, 0, stream>>>(
        df.sel_pred_cb, df.sel_succ_cb, ws.sel_h, ws.cand_ids, ws.unary_vals,
        anchor_token, greedy, temperature, ws.uniforms, ws.draft_out, ws.q_rows_out, d_meta);
}

void dflash2_draft_batch(cublasHandle_t cublas,
                         const DFlash2Weights& df,
                         const __nv_bfloat16* target_embed,
                         const DenseMat& target_lm_head,
                         const DFlash2KvRing* const* rings,
                         DFlash2Workspace& ws,
                         __nv_bfloat16* fp8_scratch,
                         int B,
                         const int32_t* h_anchors,
                         const int*     h_pos_anchors,
                         const uint8_t* h_greedy,
                         const float*   h_temperatures,
                         const float*   h_uniforms_flat,
                         cudaStream_t stream) {
    if (!df.loaded || B <= 0) return;
    if (B == 1) {
        dflash2_draft_block(cublas, df, target_embed, target_lm_head, *rings[0], ws, fp8_scratch,
                            h_anchors[0], h_pos_anchors[0], h_greedy[0] != 0, h_temperatures[0],
                            h_uniforms_flat, stream, nullptr);
        return;
    }

    const int T_tot = B * kDfBlock;
    const int P_tot = B * kDfDrafts;
    const int32_t a0 = h_anchors[0];
    const int32_t a1 = (B > 1) ? h_anchors[1] : 0;
    const int32_t a2 = (B > 2) ? h_anchors[2] : 0;
    const int32_t a3 = (B > 3) ? h_anchors[3] : 0;

    k_df_fill_block_ids_batch<<<1, 32, 0, stream>>>(ws.block_ids, B, a0, a1, a2, a3);
    embed_lookup_bf16(target_embed, ws.block_ids, ws.residual, T_tot, false, stream);

    const size_t layer_stride = (size_t)kDfRingCap * kDfKVHeads * kDfHeadDim;
    dim3 g_qk(kDfBlock, kDfQHeads + kDfKVHeads);
    dim3 g_att(kDfSplits, kDfKVHeads);

    rmsnorm_plain_bf16(ws.residual, df.layers[0].input_norm, ws.normed, T_tot, kHidden, stream);
    for (int l = 0; l < kDfLayers; ++l) {
        const DFlash2LayerWeights& dl = df.layers[l];

        bf16_linear(cublas, dl.attn_conv_proj, ws.normed, ws.conv_coeff, T_tot, kDfConvProjDim, kHidden, stream, false);
        k_df_grouped_conv_u4<<<T_tot, 256, 0, stream>>>(ws.normed, ws.conv_coeff, dl.attn_conv_base, ws.conv_in, 0);

        if (!dense_linear_3way_smallm(dl.q_proj, ws.q_buf, dl.k_proj, ws.k_buf, dl.v_proj, ws.v_buf,
                                      ws.conv_in, T_tot, stream)) {
            dense_linear(cublas, dl.q_proj, ws.conv_in, ws.q_buf, T_tot, fp8_scratch, stream, false);
            dense_linear(cublas, dl.k_proj, ws.conv_in, ws.k_buf, T_tot, fp8_scratch, stream, false);
            dense_linear(cublas, dl.v_proj, ws.conv_in, ws.v_buf, T_tot, fp8_scratch, stream, false);
        }

        for (int b = 0; b < B; ++b) {
            __nv_bfloat16* qb = ws.q_buf    + (size_t)b * kDfBlock * kDfQDim;
            __nv_bfloat16* kb = ws.k_buf    + (size_t)b * kDfBlock * kDfKVDim;
            __nv_bfloat16* vb = ws.v_buf    + (size_t)b * kDfBlock * kDfKVDim;
            __nv_bfloat16* ob = ws.attn_out + (size_t)b * kDfBlock * kDfQDim;
            k_df_qk_norm_rope<<<g_qk, 128, 0, stream>>>(qb, kb, dl.q_norm, dl.k_norm, h_pos_anchors[b], nullptr);
            k_df_sliding_attn_mma_split1<<<g_att, 256, 0, stream>>>(
                qb, kb, vb,
                rings[b]->k_ring + (size_t)l * layer_stride,
                rings[b]->v_ring + (size_t)l * layer_stride,
                ws.split_o, ws.split_ml, h_pos_anchors[b], nullptr);
            k_df_sliding_attn_split2<<<kDfBlock * kDfQHeads, 128, 0, stream>>>(
                ws.split_o, ws.split_ml, ob);
        }

        dense_linear(cublas, dl.o_proj, ws.attn_out, ws.proj_out, T_tot, fp8_scratch, stream, false);
        k_df_grouped_conv_add_norm_u4<<<T_tot, 256, 0, stream>>>(
            ws.proj_out, ws.conv_coeff, dl.attn_conv_base, ws.residual, dl.post_attn_norm, ws.normed);

        bf16_linear(cublas, dl.mlp_conv_proj, ws.normed, ws.conv_coeff, T_tot, kDfConvProjDim, kHidden, stream, false);
        k_df_grouped_conv_u4<<<T_tot, 256, 0, stream>>>(ws.normed, ws.conv_coeff, dl.mlp_conv_base, ws.conv_in, 0);

        if (!dense_linear_silu_gate_up_smallm(dl.gate_proj, dl.up_proj, ws.conv_in, ws.mlp_gate, T_tot, stream)) {
            dense_linear(cublas, dl.gate_proj, ws.conv_in, ws.mlp_gate, T_tot, fp8_scratch, stream, false);
            dense_linear(cublas, dl.up_proj,   ws.conv_in, ws.mlp_up,   T_tot, fp8_scratch, stream, false);
            const int n_mlp_u4 = (T_tot * kDfFF) >> 3;
            k_df_silu_mul_u4<<<(n_mlp_u4 + 255) / 256, 256, 0, stream>>>(ws.mlp_gate, ws.mlp_up, n_mlp_u4);
        }
        dense_linear(cublas, dl.down_proj, ws.mlp_gate, ws.proj_out, T_tot, fp8_scratch, stream, false);
        const __nv_bfloat16* next_nw = (l + 1 < kDfLayers) ? df.layers[l + 1].input_norm : df.norm;
        k_df_grouped_conv_add_norm_u4<<<T_tot, 256, 0, stream>>>(
            ws.proj_out, ws.conv_coeff, dl.mlp_conv_base, ws.residual, next_nw, ws.normed);
    }

    k_df_pack_pred_h<<<P_tot, 256, 0, stream>>>(ws.normed, ws.proj_out);

    lm_head_f32(cublas, target_lm_head, ws.proj_out, ws.logits_f32, P_tot, fp8_scratch, stream);
    topk_rows_f32(ws.logits_f32, ws.cand_ids, ws.unary_vals, ws.topk_tmp_v, ws.topk_tmp_i,
                  P_tot, kVocab, kDfSelTopK, stream);

    bf16_linear(cublas, df.sel_hidden_proj, ws.proj_out, ws.sel_h, P_tot, kDfSelRank, kHidden, stream, false);
    bool any_stoch = false;
    for (int b = 0; b < B; ++b) if (!h_greedy[b]) any_stoch = true;
    if (any_stoch && h_uniforms_flat) {
        CUDA_CHECK(cudaMemcpyAsync(ws.uniforms, h_uniforms_flat, (size_t)P_tot * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
    }
    for (int b = 0; b < B; ++b) {
        const size_t p_off = (size_t)b * kDfDrafts;
        k_df_selector_walk<<<1, 512, 0, stream>>>(
            df.sel_pred_cb, df.sel_succ_cb,
            ws.sel_h      + p_off * kDfSelRank,
            ws.cand_ids   + p_off * kDfSelTopK,
            ws.unary_vals + p_off * kDfSelTopK,
            h_anchors[b], h_greedy[b] != 0, h_temperatures[b],
            ws.uniforms   + p_off,
            ws.draft_out  + p_off,
            ws.q_rows_out + p_off * kDfSelTopK,
            nullptr);
    }
}

void dflash2_draft_batch_meta(cublasHandle_t cublas,
                              const DFlash2Weights& df,
                              const __nv_bfloat16* target_embed,
                              const DenseMat& target_lm_head,
                              const BatchStepMeta* d_meta,
                              DFlash2Workspace& ws,
                              __nv_bfloat16* fp8_scratch,
                              int B, int blk,
                              cudaStream_t stream,
                              int tree_N,
                              bool tree_pairwise,
                              float greedy_tree_temp) {
    if (!df.loaded || B <= 0 || blk < 2 || blk > kDfBlock) return;
    const int n_drafts = blk - 1;
    const int T_tot = B * blk;
    const int P_tot = B * n_drafts;

    k_df_fill_block_ids_batch_meta<<<1, 64, 0, stream>>>(ws.block_ids, d_meta, B, blk);
    embed_lookup_bf16(target_embed, ws.block_ids, ws.residual, T_tot, false, stream);

    rmsnorm_plain_bf16(ws.residual, df.layers[0].input_norm, ws.normed, T_tot, kHidden, stream);
    for (int l = 0; l < kDfLayers; ++l) {
        const DFlash2LayerWeights& dl = df.layers[l];

        bf16_linear(cublas, dl.attn_conv_proj, ws.normed, ws.conv_coeff, T_tot, kDfConvProjDim, kHidden, stream, false);
        k_df_grouped_conv_u4<<<T_tot, 256, 0, stream>>>(ws.normed, ws.conv_coeff, dl.attn_conv_base, ws.conv_in, 0, blk);

        if (!dense_linear_3way_smallm(dl.q_proj, ws.q_buf, dl.k_proj, ws.k_buf, dl.v_proj, ws.v_buf,
                                      ws.conv_in, T_tot, stream)) {
            dense_linear(cublas, dl.q_proj, ws.conv_in, ws.q_buf, T_tot, fp8_scratch, stream, false);
            dense_linear(cublas, dl.k_proj, ws.conv_in, ws.k_buf, T_tot, fp8_scratch, stream, false);
            dense_linear(cublas, dl.v_proj, ws.conv_in, ws.v_buf, T_tot, fp8_scratch, stream, false);
        }

        // Single-launch 3D-grid QK norm/RoPE + Split-14 sliding attn + split2 across ALL B slots!
        k_df_qk_norm_rope_batch<<<dim3(blk, kDfQHeads + kDfKVHeads, B), 128, 0, stream>>>(
            ws.q_buf, ws.k_buf, dl.q_norm, dl.k_norm, d_meta, blk);
        k_df_sliding_attn_mma_split1_batch<<<dim3(kDfSplits, kDfKVHeads, B), 256, 0, stream>>>(
            ws.q_buf, ws.k_buf, ws.v_buf, d_meta, l, ws.split_o, ws.split_ml, blk);
        k_df_sliding_attn_split2<<<T_tot * kDfQHeads, 128, 0, stream>>>(
            ws.split_o, ws.split_ml, ws.attn_out);

        dense_linear(cublas, dl.o_proj, ws.attn_out, ws.proj_out, T_tot, fp8_scratch, stream, false);
        k_df_grouped_conv_add_norm_u4<<<T_tot, 256, 0, stream>>>(
            ws.proj_out, ws.conv_coeff, dl.attn_conv_base, ws.residual, dl.post_attn_norm, ws.normed, blk);

        bf16_linear(cublas, dl.mlp_conv_proj, ws.normed, ws.conv_coeff, T_tot, kDfConvProjDim, kHidden, stream, false);
        k_df_grouped_conv_u4<<<T_tot, 256, 0, stream>>>(ws.normed, ws.conv_coeff, dl.mlp_conv_base, ws.conv_in, 0, blk);

        if (!dense_linear_silu_gate_up_smallm(dl.gate_proj, dl.up_proj, ws.conv_in, ws.mlp_gate, T_tot, stream)) {
            dense_linear(cublas, dl.gate_proj, ws.conv_in, ws.mlp_gate, T_tot, fp8_scratch, stream, false);
            dense_linear(cublas, dl.up_proj,   ws.conv_in, ws.mlp_up,   T_tot, fp8_scratch, stream, false);
            const int n_mlp_u4 = (T_tot * kDfFF) >> 3;
            k_df_silu_mul_u4<<<(n_mlp_u4 + 255) / 256, 256, 0, stream>>>(ws.mlp_gate, ws.mlp_up, n_mlp_u4);
        }
        dense_linear(cublas, dl.down_proj, ws.mlp_gate, ws.proj_out, T_tot, fp8_scratch, stream, false);
        const __nv_bfloat16* next_nw = (l + 1 < kDfLayers) ? df.layers[l + 1].input_norm : df.norm;
        k_df_grouped_conv_add_norm_u4<<<T_tot, 256, 0, stream>>>(
            ws.proj_out, ws.conv_coeff, dl.mlp_conv_base, ws.residual, next_nw, ws.normed, blk);
    }

    k_df_pack_pred_h_blk<<<P_tot, 256, 0, stream>>>(ws.normed, ws.proj_out, blk);

    lm_head_f32(cublas, target_lm_head, ws.proj_out, ws.logits_f32, P_tot, fp8_scratch, stream);
    topk_rows_f32(ws.logits_f32, ws.cand_ids, ws.unary_vals, ws.topk_tmp_v, ws.topk_tmp_i,
                  P_tot, kVocab, kDfSelTopK, stream);

    bf16_linear(cublas, df.sel_hidden_proj, ws.proj_out, ws.sel_h, P_tot, kDfSelRank, kHidden, stream, false);
    if (tree_N >= 2 && tree_N <= kMaxTreeNodes) {
        // Best-First Pairwise-DDTree (or Pure-Marginal DDTree) over all B slots in parallel!
        k_df_ddtree_build_batch<<<B, 512, 0, stream>>>(
            df.sel_pred_cb, df.sel_succ_cb, ws.sel_h, ws.cand_ids, ws.unary_vals,
            d_meta, ws.tree_out, n_drafts, tree_N, tree_pairwise, greedy_tree_temp);
    } else {
        // Single parallel B-CTA launch for all B slots' linear CandidateSelector walks!
        k_df_selector_walk_batch<<<B, 512, 0, stream>>>(
            df.sel_pred_cb, df.sel_succ_cb, ws.sel_h, ws.cand_ids, ws.unary_vals,
            d_meta, ws.draft_out, n_drafts);
    }
}

void dflash2_test_attn_compare(const __nv_bfloat16* q_buf,
                               const __nv_bfloat16* k_buf,
                               const __nv_bfloat16* v_buf,
                               const __nv_bfloat16* k_ring_l,
                               const __nv_bfloat16* v_ring_l,
                               float* split_o,
                               float* split_ml,
                               __nv_bfloat16* out_ref,
                               __nv_bfloat16* out_fast,
                               int pos_anchor,
                               cudaStream_t stream) {
    k_df_sliding_attn_ref<<<kDfQHeads, 256, 0, stream>>>(q_buf, k_buf, v_buf, k_ring_l, v_ring_l, out_ref, pos_anchor);
    k_df_sliding_attn_mma_split1<<<dim3(kDfSplits, kDfKVHeads), 256, 0, stream>>>(
        q_buf, k_buf, v_buf, k_ring_l, v_ring_l, split_o, split_ml, pos_anchor, nullptr);
    k_df_sliding_attn_split2<<<kDfBlock * kDfQHeads, 128, 0, stream>>>(split_o, split_ml, out_fast);
}

} // namespace pico
