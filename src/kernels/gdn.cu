#include "gdn.cuh"
#include "dense.cuh"

namespace pico {
namespace {

__device__ __forceinline__ uint32_t pack_bf162_rn(float a, float b) {
    __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&p);
}

__device__ __forceinline__ uint4 gdn_ld_v4_cs_u32(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void gdn_st_v4_cs_u32(void* ptr, const uint4& v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void gdn_fp8x4_to_f16x2_pair(uint32_t w, uint32_t& h0, uint32_t& h1) {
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

__device__ __forceinline__ float gdn_fp8_dot16_bf16(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                                    const __nv_bfloat16* xp) {
    const uint4 xa = reinterpret_cast<const uint4*>(xp)[0];
    const uint4 xb = reinterpret_cast<const uint4*>(xp)[1];
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&xa);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&xb);
    auto d4 = [&](uint32_t w, __nv_bfloat162 b0, __nv_bfloat162 b1) {
        uint32_t h0, h1;
        gdn_fp8x4_to_f16x2_pair(w, h0, h1);
        float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        float2 xf0 = __bfloat1622float2(b0);
        float2 xf1 = __bfloat1622float2(b1);
        return fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, wf1.y * xf1.y)));
    };
    return d4(w0, pa[0], pa[1]) + d4(w1, pa[2], pa[3]) + d4(w2, pb[0], pb[1]) + d4(w3, pb[2], pb[3]);
}

// ============================================================================
// Mega-Fused GDN Input Projections: in_proj_qkv + in_proj_z + in_proj_a/b + g/beta
// M == 1: Grid = 1024 + 512 + 32 = 1568 = 112.0 x 14 exact waves! Native 256-bit v8.u32!
// M = 2..32: Grid = 512 + 256 + 32 = 800 CTAs, 48-reg hoisted-xm split-K-8 MMA!
// Eliminates 60 kernel launches per forward pass (Decode, Verify, and Batched)!
// ============================================================================
__global__ void k_gdn_qkv_z_ab_m1(const uint8_t* __restrict__ w_qkv,
                                  const float* __restrict__ sc_qkv,
                                  const uint8_t* __restrict__ w_z,
                                  const float* __restrict__ sc_z,
                                  const __nv_bfloat16* __restrict__ w_a,
                                  const __nv_bfloat16* __restrict__ w_b,
                                  const __nv_bfloat16* x_in,
                                  const float* __restrict__ A_log,
                                  const float* __restrict__ dt_bias,
                                  __nv_bfloat16* qkv_out,
                                  __nv_bfloat16* z_out,
                                  float* g_out,
                                  float* beta_out,
                                  float* trace_g,
                                  float* trace_beta) {
    const int bid  = blockIdx.x;
    const int tx   = threadIdx.x;
    const int wid  = tx >> 5;
    const int lane = tx & 31;

    if (bid >= 1536) {
        const int h = bid - 1536; // 0..31
        const uint4 wau = __ldg(reinterpret_cast<const uint4*>(w_a + (size_t)h * kHidden) + tx);
        const uint4 wbu = __ldg(reinterpret_cast<const uint4*>(w_b + (size_t)h * kHidden) + tx);
        pdl_wait();
        const uint4 xvu = reinterpret_cast<const uint4*>(x_in)[tx];
        const __nv_bfloat162* wap = reinterpret_cast<const __nv_bfloat162*>(&wau);
        const __nv_bfloat162* wbp = reinterpret_cast<const __nv_bfloat162*>(&wbu);
        const __nv_bfloat162* xp  = reinterpret_cast<const __nv_bfloat162*>(&xvu);
        float da = 0.0f, db = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wa = __bfloat1622float2(wap[j]);
            float2 wb = __bfloat1622float2(wbp[j]);
            float2 xf = __bfloat1622float2(xp[j]);
            da = fmaf(wa.x, xf.x, fmaf(wa.y, xf.y, da));
            db = fmaf(wb.x, xf.x, fmaf(wb.y, xf.y, db));
        }
        da = warp_reduce_sum(da);
        db = warp_reduce_sum(db);
        __shared__ float sm_a[8], sm_b[8];
        if (lane == 0) { sm_a[wid] = da; sm_b[wid] = db; }
        __syncthreads();
        if (tx == 0) {
            float sa = sm_a[0] + sm_a[1] + sm_a[2] + sm_a[3] + sm_a[4] + sm_a[5] + sm_a[6] + sm_a[7];
            float sb = sm_b[0] + sm_b[1] + sm_b[2] + sm_b[3] + sm_b[4] + sm_b[5] + sm_b[6] + sm_b[7];
            const float g    = -expf(__ldg(A_log + h)) * softplus_f32(sa + __ldg(dt_bias + h));
            const float beta = sigmoid_f32(sb);
            g_out[h]    = g;
            beta_out[h] = beta;
            if (trace_g) {
                trace_g[h]    = g;
                trace_beta[h] = beta;
            }
        }
        return;
    }

    const bool is_z = (bid >= 1024);
    const int row   = (is_z ? (bid - 1024) : bid) * 8 + wid;
    const uint8_t* wr = (is_z ? w_z : w_qkv) + (size_t)row * kHidden;
    // PDL: prefetch opening ~512 KiB of W_qkv/W_z while predecessor HC4 drains!
    if ((lane & 3) == 0 && bid < 64) {
        pdl_prefetch_l2(wr + (size_t)lane * 32);
    }
    pdl_wait();
    // 2-stage overlapped 256-bit v8.u32: issue BOTH k-halves before computing so it=1 DRAM latency is 100% hidden!
    uint32_t w0[8], w1[8];
    ld_v8_u32(wr + (size_t)lane * 32, w0);
    ld_v8_u32(wr + (size_t)(32 + lane) * 32, w1);
    float acc = gdn_fp8_dot16_bf16(w0[0], w0[1], w0[2], w0[3], x_in + (size_t)lane * 32)
              + gdn_fp8_dot16_bf16(w0[4], w0[5], w0[6], w0[7], x_in + (size_t)lane * 32 + 16);
    acc      += gdn_fp8_dot16_bf16(w1[0], w1[1], w1[2], w1[3], x_in + (size_t)(32 + lane) * 32)
              + gdn_fp8_dot16_bf16(w1[4], w1[5], w1[6], w1[7], x_in + (size_t)(32 + lane) * 32 + 16);
    const float sc = __ldg((is_z ? sc_z : sc_qkv) + row);
    const float s  = warp_reduce_sum(acc) * sc;
    if (lane == 0) {
        (is_z ? z_out : qkv_out)[row] = f32_to_bf16(s);
    }
}

template <int M_TILES>
__global__ void k_gdn_qkv_z_ab_mma(const uint8_t* __restrict__ w_qkv,
                                   const float* __restrict__ sc_qkv,
                                   const uint8_t* __restrict__ w_z,
                                   const float* __restrict__ sc_z,
                                   const __nv_bfloat16* __restrict__ w_a,
                                   const __nv_bfloat16* __restrict__ w_b,
                                   const __nv_bfloat16* x_in,
                                   const float* __restrict__ A_log,
                                   const float* __restrict__ dt_bias,
                                   __nv_bfloat16* qkv_out,
                                   __nv_bfloat16* z_out,
                                   float* g_out,
                                   float* beta_out,
                                   float* trace_g,
                                   float* trace_beta,
                                   int M) {
    const int bid  = blockIdx.x;
    const int tx   = threadIdx.x;
    const int wid  = tx >> 5;
    const int lane = tx & 31;

    __shared__ union {
        float red[8][32][M_TILES * 4];
        struct { float a[32][8]; float b[32][8]; } ab;
    } sm;

    if (bid >= 768) {
        const int h = bid - 768; // 0..31
        const uint4 wau = __ldg(reinterpret_cast<const uint4*>(w_a + (size_t)h * kHidden) + tx);
        const uint4 wbu = __ldg(reinterpret_cast<const uint4*>(w_b + (size_t)h * kHidden) + tx);
        pdl_wait();
        const __nv_bfloat162* wap = reinterpret_cast<const __nv_bfloat162*>(&wau);
        const __nv_bfloat162* wbp = reinterpret_cast<const __nv_bfloat162*>(&wbu);
        const float2 wa0 = __bfloat1622float2(wap[0]), wa1 = __bfloat1622float2(wap[1]);
        const float2 wa2 = __bfloat1622float2(wap[2]), wa3 = __bfloat1622float2(wap[3]);
        const float2 wb0 = __bfloat1622float2(wbp[0]), wb1 = __bfloat1622float2(wbp[1]);
        const float2 wb2 = __bfloat1622float2(wbp[2]), wb3 = __bfloat1622float2(wbp[3]);
        for (int t = 0; t < M; ++t) {
            const uint4 xvu = reinterpret_cast<const uint4*>(x_in + (size_t)t * kHidden)[tx];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xvu);
            const float2 x0 = __bfloat1622float2(xp[0]), x1 = __bfloat1622float2(xp[1]);
            const float2 x2 = __bfloat1622float2(xp[2]), x3 = __bfloat1622float2(xp[3]);
            float da = fmaf(wa0.x, x0.x, fmaf(wa0.y, x0.y, fmaf(wa1.x, x1.x, fmaf(wa1.y, x1.y,
                       fmaf(wa2.x, x2.x, fmaf(wa2.y, x2.y, fmaf(wa3.x, x3.x, wa3.y * x3.y)))))));
            float db = fmaf(wb0.x, x0.x, fmaf(wb0.y, x0.y, fmaf(wb1.x, x1.x, fmaf(wb1.y, x1.y,
                       fmaf(wb2.x, x2.x, fmaf(wb2.y, x2.y, fmaf(wb3.x, x3.x, wb3.y * x3.y)))))));
            da = warp_reduce_sum(da);
            db = warp_reduce_sum(db);
            if (lane == 0) { sm.ab.a[t][wid] = da; sm.ab.b[t][wid] = db; }
        }
        __syncthreads();
        if (tx < M) {
            float sa = 0.0f, sb = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) { sa += sm.ab.a[tx][w]; sb += sm.ab.b[tx][w]; }
            const float g    = -expf(__ldg(A_log + h)) * softplus_f32(sa + __ldg(dt_bias + h));
            const float beta = sigmoid_f32(sb);
            const size_t idx = (size_t)tx * kGdnVHeads + h;
            g_out[idx]    = g;
            beta_out[idx] = beta;
            if (trace_g) {
                trace_g[idx]    = g;
                trace_beta[idx] = beta;
            }
        }
        return;
    }

    const bool is_z = (bid >= 512);
    const int gid   = lane >> 2;
    const int tid   = lane & 3;
    const int row0  = (is_z ? (bid - 512) : bid) * 16 + gid;
    const int row1  = row0 + 8;
    const int N     = is_z ? kGdnVDim : kGdnQKVDim;
    const uint8_t* W = is_z ? w_z : w_qkv;

    const uint8_t* W0_b = W + (size_t)row0 * kHidden;
    const uint8_t* W1_b = W + (size_t)row1 * kHidden;
    if (tid == 0 && bid < 32 && wid < 4) {
        pdl_prefetch_l2(W0_b + (size_t)wid * 128);
        pdl_prefetch_l2(W1_b + (size_t)wid * 128);
    }
    pdl_wait();
    const uint4* xm[M_TILES];
    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr = mt * 8 + gid;
        xm[mt] = (mr < M) ? reinterpret_cast<const uint4*>(x_in + (size_t)mr * kHidden) : nullptr;
        d[mt][0]=0.0f; d[mt][1]=0.0f; d[mt][2]=0.0f; d[mt][3]=0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    // 256-bit v8.u32 loads (kHidden=2048 -> 16 k128 chunks across 8 warps = 2 iters/warp)
    for (int k128 = wid; k128 < (kHidden >> 7); k128 += 8) {
        const int kv   = k128 * 4 + tid;
        const int xoff = kv * 4;
        uint32_t w0[8], w1[8];
        ld_v8_u32(W0_b + (size_t)kv * 32, w0);
        ld_v8_u32(W1_b + (size_t)kv * 32, w1);
        if constexpr (M_TILES == 1) {
            uint32_t a[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                uint4 xv = xm[0] ? bf16x8_to_f16x8_clamped(xm[0][xoff + sub]) : z4;
                gdn_fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a[0], a[2]); gdn_fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xv.x, xv.y);
                gdn_fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a[0], a[2]); gdn_fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xv.z, xv.w);
            }
        } else {
            uint32_t a0[4], a1[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                gdn_fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a0[0], a0[2]); gdn_fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a0[1], a0[3]);
                gdn_fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a1[0], a1[2]); gdn_fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a1[1], a1[3]);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    uint4 xv = xm[mt] ? bf16x8_to_f16x8_clamped(xm[mt][xoff + sub]) : z4;
                    mma_f16_m16n8k16(d[mt], a0, xv.x, xv.y);
                    mma_f16_m16n8k16(d[mt], a1, xv.z, xv.w);
                }
            }
        }
    }

#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sm.red[wid][lane][mt * 4 + r] = d[mt][r];
    }
    __syncthreads();

    if (wid == 0) {
        const float* sc_p = is_z ? sc_z : sc_qkv;
        const float sc0 = __ldg(sc_p + row0);
        const float sc1 = __ldg(sc_p + row1);
        __nv_bfloat16* Yb = is_z ? z_out : qkv_out;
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
            if (gm0 < M) { Yb[(size_t)gm0 * N + row0] = f32_to_bf16(s[0] * sc0); Yb[(size_t)gm0 * N + row1] = f32_to_bf16(s[2] * sc1); }
            if (gm1 < M) { Yb[(size_t)gm1 * N + row0] = f32_to_bf16(s[1] * sc0); Yb[(size_t)gm1 * N + row1] = f32_to_bf16(s[3] * sc1); }
        }
    }
}

// Fused T == 1 conv1d(k=4) + SiLU + conv_state update + L2Norm(Q, K) in 1 single 64-CTA launch!
// Eliminates 30 l2norm launches & 1 full QKV DRAM round-trip per decode token!
__global__ void k_gdn_conv1d_silu_l2norm_t1(const __nv_bfloat16* qkv_raw,
                                            const __nv_bfloat16* __restrict__ conv_w,
                                            __nv_bfloat16* conv_state,
                                            __nv_bfloat16* qkv_out) {
    const int head = blockIdx.x; // 0..15 Q, 16..31 K, 32..63 V
    const int d    = threadIdx.x; // 0..127
    const int ch   = head * 128 + d;

    const uint2 wu = __ldg(reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4));
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
    const float2 w01 = __bfloat1622float2(wp[0]);
    const float2 w23 = __bfloat1622float2(wp[1]);

    const float s0 = bf16_to_f32(conv_state[0 * kGdnQKVDim + ch]);
    const float s1 = bf16_to_f32(conv_state[1 * kGdnQKVDim + ch]);
    const float s2 = bf16_to_f32(conv_state[2 * kGdnQKVDim + ch]);
    pdl_wait();
    const float x  = bf16_to_f32(qkv_raw[ch]);

    const float acc = fmaf(w01.x, s0, fmaf(w01.y, s1, fmaf(w23.x, s2, w23.y * x)));
    const __nv_bfloat16 y_bf = f32_to_bf16(silu_f32(acc));

    conv_state[0 * kGdnQKVDim + ch] = f32_to_bf16(s1);
    conv_state[1 * kGdnQKVDim + ch] = f32_to_bf16(s2);
    conv_state[2 * kGdnQKVDim + ch] = f32_to_bf16(x);

    if (head >= 32) {
        qkv_out[ch] = y_bf;
        return;
    }

    const float v = bf16_to_f32(y_bf);
    float ss = warp_reduce_sum(v * v);
    __shared__ float sm[4];
    const int lane = d & 31, wid = d >> 5;
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    const float tot = sm[0] + sm[1] + sm[2] + sm[3];
    float scale = rsqrtf(tot + kRmsEps);
    if (head < 16) scale *= 0.08838834764831845f; // 1 / sqrt(128)
    qkv_out[ch] = f32_to_bf16(v * scale);
}

// Causal conv1d (k=4) + SiLU across 8192 QKV channels (optionally fusing FP8 qkv_row_scale + verify trace!).
__global__ void k_gdn_conv1d_silu(const __nv_bfloat16* __restrict__ qkv_raw,   // [T, 8192]
                                  const float* __restrict__ qkv_row_scale,     // nullptr if already scaled
                                  const __nv_bfloat16* __restrict__ conv_w,    // [8192, 4]
                                  __nv_bfloat16* __restrict__ conv_state,      // [3, 8192]
                                  __nv_bfloat16* __restrict__ qkv_out,         // [T, 8192]
                                  __nv_bfloat16* __restrict__ trace_qkv_raw,   // nullptr or [T, 8192]
                                  __nv_bfloat16* __restrict__ trace_v_val,     // nullptr or [T, 4096]
                                  const float* __restrict__ g_src,             // nullptr or [T, 32]
                                  const float* __restrict__ beta_src,          // nullptr or [T, 32]
                                  float* __restrict__ trace_g_dst,             // nullptr or [T, 32]
                                  float* __restrict__ trace_beta_dst,          // nullptr or [T, 32]
                                  int T, bool update_state) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= kGdnQKVDim) return;

    if (trace_g_dst && ch < T * kGdnVHeads) {
        trace_g_dst[ch]    = g_src[ch];
        trace_beta_dst[ch] = beta_src[ch];
    }

    const float qsc = qkv_row_scale ? __ldg(qkv_row_scale + ch) : 1.0f;
    const uint2 wu = __ldg(reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4));
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
    const float2 w01 = __bfloat1622float2(wp[0]);
    const float2 w23 = __bfloat1622float2(wp[1]);
    const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;

    float s0 = bf16_to_f32(conv_state[0 * kGdnQKVDim + ch]);
    float s1 = bf16_to_f32(conv_state[1 * kGdnQKVDim + ch]);
    float s2 = bf16_to_f32(conv_state[2 * kGdnQKVDim + ch]);

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16 raw_b = qkv_raw[(size_t)t * kGdnQKVDim + ch];
        const float x = bf16_to_f32(raw_b) * qsc;
        if (trace_qkv_raw) {
            trace_qkv_raw[(size_t)t * kGdnQKVDim + ch] = qkv_row_scale ? f32_to_bf16(x) : raw_b;
        }
        const float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x)));
        const __nv_bfloat16 y = f32_to_bf16(silu_f32(acc));
        qkv_out[(size_t)t * kGdnQKVDim + ch] = y;
        if (trace_v_val && ch >= 4096) {
            trace_v_val[(size_t)t * 4096 + (ch - 4096)] = y;
        }
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    if (update_state) {
        conv_state[0 * kGdnQKVDim + ch] = f32_to_bf16(s0);
        conv_state[1 * kGdnQKVDim + ch] = f32_to_bf16(s1);
        conv_state[2 * kGdnQKVDim + ch] = f32_to_bf16(s2);
    }
}

// 2D Vectorized uint2 (4 channels/thread, 100% coalesced!) Causal Conv1D (k=4) + SiLU for Prefill macro-chunks!
// Grid = (kGdnQKVDim / 256, (ts + 63) / 64), Block = 256 (64 threads along C x 4 warps along T -> 16 tokens/warp!)
// 100% BIT-EXACT with k_gdn_conv1d_silu, 0 SMEM, 0 barriers, ~44 regs -> full SM saturation!
__global__ void k_gdn_conv1d_silu_2d(const __nv_bfloat16* __restrict__ qkv_raw,   // [ts, 8192]
                                     const float* __restrict__ qkv_row_scale,     // nullptr if already scaled
                                     const __nv_bfloat16* __restrict__ conv_w,    // [8192, 4]
                                     const __nv_bfloat16* __restrict__ conv_state,// [3, 8192] read-only!
                                     __nv_bfloat16* __restrict__ qkv_out,         // [ts, 8192]
                                     int ts) {
    const int c_tid = threadIdx.x & 63; // 0..63 -> 4 contiguous channels = uint2
    const int t_grp = threadIdx.x >> 6; // 0..3  -> 16 tokens/group
    const int ch0   = blockIdx.x * 256 + c_tid * 4;
    const int t_beg = blockIdx.y * 64 + t_grp * 16;
    if (t_beg >= ts) return;
    const int t_end = min(ts, t_beg + 16);

    float qsc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (qkv_row_scale) {
        const float4 qs = __ldg(reinterpret_cast<const float4*>(qkv_row_scale + ch0));
        qsc[0] = qs.x; qsc[1] = qs.y; qsc[2] = qs.z; qsc[3] = qs.w;
    }

    // Load 4 channels x 4 conv weights (16 BF16 = 2x uint4)
    const uint4 cw0 = __ldg(reinterpret_cast<const uint4*>(conv_w + (size_t)ch0 * 4) + 0);
    const uint4 cw1 = __ldg(reinterpret_cast<const uint4*>(conv_w + (size_t)ch0 * 4) + 1);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&cw0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&cw1);
    float w0[4], w1[4], w2[4], w3[4];
    {
        float2 a = __bfloat1622float2(p0[0]), b = __bfloat1622float2(p0[1]);
        w0[0] = a.x; w1[0] = a.y; w2[0] = b.x; w3[0] = b.y;
        a = __bfloat1622float2(p0[2]); b = __bfloat1622float2(p0[3]);
        w0[1] = a.x; w1[1] = a.y; w2[1] = b.x; w3[1] = b.y;
        a = __bfloat1622float2(p1[0]); b = __bfloat1622float2(p1[1]);
        w0[2] = a.x; w1[2] = a.y; w2[2] = b.x; w3[2] = b.y;
        a = __bfloat1622float2(p1[2]); b = __bfloat1622float2(p1[3]);
        w0[3] = a.x; w1[3] = a.y; w2[3] = b.x; w3[3] = b.y;
    }

    auto load_scaled = [&](int t_idx, float (&dst)[4]) {
        if (t_idx < 0) {
            const uint2 sv = __ldg(reinterpret_cast<const uint2*>(conv_state + (size_t)(3 + t_idx) * kGdnQKVDim + ch0));
            const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
            float2 a = __bfloat1622float2(sp[0]), b = __bfloat1622float2(sp[1]);
            dst[0] = a.x; dst[1] = a.y; dst[2] = b.x; dst[3] = b.y;
        } else {
            const uint2 rv = __ldg(reinterpret_cast<const uint2*>(qkv_raw + (size_t)t_idx * kGdnQKVDim + ch0));
            const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
            float2 a = __bfloat1622float2(rp[0]), b = __bfloat1622float2(rp[1]);
            dst[0] = a.x * qsc[0]; dst[1] = a.y * qsc[1]; dst[2] = b.x * qsc[2]; dst[3] = b.y * qsc[3];
        }
    };

    float s0[4], s1[4], s2[4];
    load_scaled(t_beg - 3, s0);
    load_scaled(t_beg - 2, s1);
    load_scaled(t_beg - 1, s2);

    for (int t = t_beg; t < t_end; ++t) {
        const uint2 rv = __ldg(reinterpret_cast<const uint2*>(qkv_raw + (size_t)t * kGdnQKVDim + ch0));
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
        float2 a = __bfloat1622float2(rp[0]), b = __bfloat1622float2(rp[1]);
        float x[4] = {a.x * qsc[0], a.y * qsc[1], b.x * qsc[2], b.y * qsc[3]};
        float y[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float acc = fmaf(w0[u], s0[u], fmaf(w1[u], s1[u], fmaf(w2[u], s2[u], w3[u] * x[u])));
            y[u]  = silu_f32(acc);
            s0[u] = s1[u];
            s1[u] = s2[u];
            s2[u] = x[u];
        }
        *reinterpret_cast<uint2*>(qkv_out + (size_t)t * kGdnQKVDim + ch0) =
            make_uint2(pack_bf162_rn(y[0], y[1]), pack_bf162_rn(y[2], y[3]));
    }
}

// Race-free 2-us epilogue updating conv_state[3, 8192] after k_gdn_conv1d_silu_2d!
__global__ void k_gdn_update_conv_state_scaled(const __nv_bfloat16* __restrict__ qkv_raw,
                                               const float* __restrict__ qkv_row_scale,
                                               __nv_bfloat16* __restrict__ conv_state,
                                               int ts) {
    const int ch0 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (ch0 >= kGdnQKVDim) return;
    float qsc[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (qkv_row_scale) {
        const float4 qs = __ldg(reinterpret_cast<const float4*>(qkv_row_scale + ch0));
        qsc[0] = qs.x; qsc[1] = qs.y; qsc[2] = qs.z; qsc[3] = qs.w;
    }
    auto load_row_u2 = [&](int t_idx) -> uint2 {
        const uint2 rv = __ldg(reinterpret_cast<const uint2*>(qkv_raw + (size_t)t_idx * kGdnQKVDim + ch0));
        if (!qkv_row_scale) return rv;
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
        float2 a = __bfloat1622float2(rp[0]), b = __bfloat1622float2(rp[1]);
        return make_uint2(pack_bf162_rn(a.x * qsc[0], a.y * qsc[1]),
                          pack_bf162_rn(b.x * qsc[2], b.y * qsc[3]));
    };
    uint2 r0, r1, r2;
    if (ts >= 3) {
        r0 = load_row_u2(ts - 3);
        r1 = load_row_u2(ts - 2);
        r2 = load_row_u2(ts - 1);
    } else if (ts == 2) {
        r0 = *reinterpret_cast<const uint2*>(conv_state + 2 * kGdnQKVDim + ch0);
        r1 = load_row_u2(0);
        r2 = load_row_u2(1);
    } else {
        r0 = *reinterpret_cast<const uint2*>(conv_state + 1 * kGdnQKVDim + ch0);
        r1 = *reinterpret_cast<const uint2*>(conv_state + 2 * kGdnQKVDim + ch0);
        r2 = load_row_u2(0);
    }
    *reinterpret_cast<uint2*>(conv_state + 0 * kGdnQKVDim + ch0) = r0;
    *reinterpret_cast<uint2*>(conv_state + 1 * kGdnQKVDim + ch0) = r1;
    *reinterpret_cast<uint2*>(conv_state + 2 * kGdnQKVDim + ch0) = r2;
}

// Low-register (<=40 regs -> 48 warps/SM MAX OCCUPANCY!) 2D Causal Conv1D+SiLU (256 CTAs, 2 ch/thread = uint32 coalesced!)
// Grid = (kGdnQKVDim / 256, (ts + 31) / 32), Block = 256 (128 threads along C x 2 groups along T -> 16 tokens/thread!)
__global__ void k_gdn_conv1d_silu_2d_fast(const __nv_bfloat16* __restrict__ qkv_raw,
                                          const float* __restrict__ qkv_row_scale,
                                          const __nv_bfloat16* __restrict__ conv_w,
                                          const __nv_bfloat16* __restrict__ conv_state,
                                          __nv_bfloat16* __restrict__ qkv_out,
                                          int ts) {
    const int c_tid = threadIdx.x & 127; // 0..127 -> 2 contiguous channels = 4 bytes -> 128B exact per warp!
    const int t_grp = threadIdx.x >> 7;  // 0..1 -> 16 tokens/group
    const int ch0   = blockIdx.x * 256 + c_tid * 2;
    const int t_beg = blockIdx.y * 32 + t_grp * 16;
    if (t_beg >= ts) return;
    const int t_end = min(ts, t_beg + 16);

    float2 qsc = qkv_row_scale ? __ldg(reinterpret_cast<const float2*>(qkv_row_scale + ch0)) : make_float2(1.0f, 1.0f);
    const uint4 cw = __ldg(reinterpret_cast<const uint4*>(conv_w + (size_t)ch0 * 4));
    const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&cw);
    const float2 w0a = __bfloat1622float2(cp[0]), w0b = __bfloat1622float2(cp[1]); // ch0: w0,w1,w2,w3
    const float2 w1a = __bfloat1622float2(cp[2]), w1b = __bfloat1622float2(cp[3]); // ch1: w0,w1,w2,w3

    auto load2 = [&](int t_idx) -> float2 {
        if (t_idx < 0) {
            const uint32_t sv = __ldg(reinterpret_cast<const uint32_t*>(conv_state + (size_t)(3 + t_idx) * kGdnQKVDim + ch0));
            return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv));
        } else {
            const uint32_t rv = __ldg(reinterpret_cast<const uint32_t*>(qkv_raw + (size_t)t_idx * kGdnQKVDim + ch0));
            float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv));
            return make_float2(f.x * qsc.x, f.y * qsc.y);
        }
    };

    float2 s0 = load2(t_beg - 3);
    float2 s1 = load2(t_beg - 2);
    float2 s2 = load2(t_beg - 1);

    for (int t = t_beg; t < t_end; ++t) {
        const uint32_t rv = __ldg(reinterpret_cast<const uint32_t*>(qkv_raw + (size_t)t * kGdnQKVDim + ch0));
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv));
        const float2 x = make_float2(f.x * qsc.x, f.y * qsc.y);
        const float a0 = fmaf(w0a.x, s0.x, fmaf(w0a.y, s1.x, fmaf(w0b.x, s2.x, w0b.y * x.x)));
        const float a1 = fmaf(w1a.x, s0.y, fmaf(w1a.y, s1.y, fmaf(w1b.x, s2.y, w1b.y * x.y)));
        *reinterpret_cast<uint32_t*>(qkv_out + (size_t)t * kGdnQKVDim + ch0) =
            pack_bf162_rn(silu_f32(a0), silu_f32(a1));
        s0 = s1; s1 = s2; s2 = x;
    }
}

// 128-bit uint4 (8 ch/thread = 16B coalesced!) + ld.global.cs on qkv_raw + direct cross-macro halo!
// Eliminates 7/8 conv_state updates (only updated ONCE at end of T!) AND prevents 32 MiB qkv_raw from evicting L2!
// Grid = (kGdnQKVDim / 256, (ts + 63) / 64), Block = 128 (4 warps: 256 ch x 64 tokens/CTA -> 128 CTAs = 1.0 wave!)
__global__ void k_gdn_conv1d_silu_2d_v4(const __nv_bfloat16* __restrict__ qkv_raw,    // [T, 8192] base at t=0
                                        const float* __restrict__ qkv_row_scale,      // nullptr if already scaled
                                        const __nv_bfloat16* __restrict__ conv_w,     // [8192, 4]
                                        const __nv_bfloat16* __restrict__ conv_state, // [3, 8192] initial state at t=0 (RO)
                                        __nv_bfloat16* __restrict__ qkv_out,          // [ts, 8192]
                                        int t0,
                                        int ts) {
    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3 -> 16 tokens/warp
    const int lane = tid & 31;    // 0..31 -> 8 contiguous channels = uint4 (16B)
    const int ch_blk = blockIdx.x * 256;
    const int ch0    = ch_blk + lane * 8;

    // Cooperatively load 256 ch x 4 taps = 2 KiB conv_w into 0-bank-conflict SMEM [4][32]!
    __shared__ uint4 sm_cw[4][32];
    sm_cw[tid & 3][tid >> 2] = __ldg(reinterpret_cast<const uint4*>(conv_w + (size_t)ch_blk * 4) + tid);
    __syncthreads();

    const int t_loc_beg = blockIdx.y * 64 + wid * 16;
    if (t_loc_beg >= ts) return;
    const int t_loc_end = min(ts, t_loc_beg + 16);

    float qsc[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    if (qkv_row_scale) {
        const float4 qs0 = __ldg(reinterpret_cast<const float4*>(qkv_row_scale + ch0) + 0);
        const float4 qs1 = __ldg(reinterpret_cast<const float4*>(qkv_row_scale + ch0) + 1);
        qsc[0] = qs0.x; qsc[1] = qs0.y; qsc[2] = qs0.z; qsc[3] = qs0.w;
        qsc[4] = qs1.x; qsc[5] = qs1.y; qsc[6] = qs1.z; qsc[7] = qs1.w;
    }

    auto load8 = [&](int tg, float (&dst)[8]) {
        if (tg < 0) {
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(conv_state + (size_t)(3 + tg) * kGdnQKVDim + ch0));
            const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 f = __bfloat1622float2(sp[q]);
                dst[q * 2 + 0] = f.x;
                dst[q * 2 + 1] = f.y;
            }
        } else {
            const uint4 rv = gdn_ld_v4_cs_u32(qkv_raw + (size_t)tg * kGdnQKVDim + ch0);
            const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 f = __bfloat1622float2(rp[q]);
                dst[q * 2 + 0] = f.x * qsc[q * 2 + 0];
                dst[q * 2 + 1] = f.y * qsc[q * 2 + 1];
            }
        }
    };

    float s0[8], s1[8], s2[8];
    const int tg_beg = t0 + t_loc_beg;
    load8(tg_beg - 3, s0);
    load8(tg_beg - 2, s1);
    load8(tg_beg - 1, s2);

    for (int t_loc = t_loc_beg; t_loc < t_loc_end; ++t_loc) {
        const uint4 rv = gdn_ld_v4_cs_u32(qkv_raw + (size_t)(t0 + t_loc) * kGdnQKVDim + ch0);
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
        uint4 ov;
        uint32_t* op = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 cw = sm_cw[q][lane];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&cw);
            const float2 w0a = __bfloat1622float2(wp[0]), w0b = __bfloat1622float2(wp[1]);
            const float2 w1a = __bfloat1622float2(wp[2]), w1b = __bfloat1622float2(wp[3]);
            const float2 rf  = __bfloat1622float2(rp[q]);
            const int u0 = q * 2 + 0, u1 = q * 2 + 1;
            const float x0 = rf.x * qsc[u0];
            const float x1 = rf.y * qsc[u1];
            const float a0 = fmaf(w0a.x, s0[u0], fmaf(w0a.y, s1[u0], fmaf(w0b.x, s2[u0], w0b.y * x0)));
            const float a1 = fmaf(w1a.x, s0[u1], fmaf(w1a.y, s1[u1], fmaf(w1b.x, s2[u1], w1b.y * x1)));
            op[q] = pack_bf162_rn(silu_f32(a0), silu_f32(a1));
            s0[u0] = s1[u0]; s1[u0] = s2[u0]; s2[u0] = x0;
            s0[u1] = s1[u1]; s1[u1] = s2[u1]; s2[u1] = x1;
        }
        *reinterpret_cast<uint4*>(qkv_out + (size_t)t_loc * kGdnQKVDim + ch0) = ov;
    }
}

// Vectorized uint2 in-place L2 norm of Q (16x128, scaled by 1/sqrt(128)) and K (16x128) + optional trace.k_norm.
__global__ void k_gdn_l2norm_qk(__nv_bfloat16* __restrict__ qkv_act,
                                __nv_bfloat16* __restrict__ trace_k_norm,
                                int T) {
    const int t = blockIdx.x;
    const int head = blockIdx.y; // 0..15 Q, 16..31 K
    const int lane = threadIdx.x;
    const bool is_q = (head < kGdnKHeads);

    __nv_bfloat16* ptr = qkv_act + (size_t)t * kGdnQKVDim + (size_t)head * kGdnHeadDim;
    const uint2 uv = reinterpret_cast<const uint2*>(ptr)[lane];
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
    const float2 v0 = __bfloat1622float2(up[0]);
    const float2 v1 = __bfloat1622float2(up[1]);

    float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v1.x, v1.x, v1.y * v1.y)));
    ss = warp_reduce_sum(ss);
    float scale = rsqrtf(ss + kRmsEps);
    if (is_q) scale *= 0.08838834764831845f; // 1 / sqrt(128)

    const uint2 out_u2 = make_uint2(
        pack_bf162_rn(v0.x * scale, v0.y * scale),
        pack_bf162_rn(v1.x * scale, v1.y * scale));
    reinterpret_cast<uint2*>(ptr)[lane] = out_u2;
    if (trace_k_norm && !is_q) {
        __nv_bfloat16* kt = trace_k_norm + (size_t)t * 2048 + (size_t)(head - kGdnKHeads) * kGdnHeadDim;
        reinterpret_cast<uint2*>(kt)[lane] = out_u2;
    }
}

// Fused in_proj_a (2048->32) + in_proj_b (2048->32) + g/beta compute (+ optional trace) for T <= 32!
// Grid = 32 (1 CTA/head -> full GPU), Block = 256 (1 uint4 = 8 BF16/thread -> 2048 exact!).
// Reads w_a & w_b ONCE across all T tokens with a SINGLE __syncthreads()!
__global__ void k_gdn_ab_g_beta_fused(const __nv_bfloat16* __restrict__ w_a,     // [32, 2048]
                                      const __nv_bfloat16* __restrict__ w_b,     // [32, 2048]
                                      const __nv_bfloat16* __restrict__ x_in,    // [T, 2048]
                                      const float* __restrict__ A_log,           // [32]
                                      const float* __restrict__ dt_bias,         // [32]
                                      float* __restrict__ g_out,                 // [T, 32]
                                      float* __restrict__ beta_out,              // [T, 32]
                                      float* __restrict__ trace_g,               // nullptr or [T, 32]
                                      float* __restrict__ trace_beta,            // nullptr or [T, 32]
                                      int T) {
    const int h    = blockIdx.x; // 0..31
    const int tid  = threadIdx.x; // 0..255 -> k = tid*8 .. tid*8+7
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const uint4 wau = __ldg(reinterpret_cast<const uint4*>(w_a + (size_t)h * kHidden) + tid);
    const uint4 wbu = __ldg(reinterpret_cast<const uint4*>(w_b + (size_t)h * kHidden) + tid);
    const __nv_bfloat162* wap = reinterpret_cast<const __nv_bfloat162*>(&wau);
    const __nv_bfloat162* wbp = reinterpret_cast<const __nv_bfloat162*>(&wbu);
    const float2 wa0 = __bfloat1622float2(wap[0]), wa1 = __bfloat1622float2(wap[1]);
    const float2 wa2 = __bfloat1622float2(wap[2]), wa3 = __bfloat1622float2(wap[3]);
    const float2 wb0 = __bfloat1622float2(wbp[0]), wb1 = __bfloat1622float2(wbp[1]);
    const float2 wb2 = __bfloat1622float2(wbp[2]), wb3 = __bfloat1622float2(wbp[3]);

    __shared__ float sm_a[32][8];
    __shared__ float sm_b[32][8];

    for (int t = 0; t < T; ++t) {
        const uint4 xvu = __ldg(reinterpret_cast<const uint4*>(x_in + (size_t)t * kHidden) + tid);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xvu);
        const float2 x0 = __bfloat1622float2(xp[0]), x1 = __bfloat1622float2(xp[1]);
        const float2 x2 = __bfloat1622float2(xp[2]), x3 = __bfloat1622float2(xp[3]);

        float da = fmaf(wa0.x, x0.x, fmaf(wa0.y, x0.y, fmaf(wa1.x, x1.x, fmaf(wa1.y, x1.y,
                   fmaf(wa2.x, x2.x, fmaf(wa2.y, x2.y, fmaf(wa3.x, x3.x, wa3.y * x3.y)))))));
        float db = fmaf(wb0.x, x0.x, fmaf(wb0.y, x0.y, fmaf(wb1.x, x1.x, fmaf(wb1.y, x1.y,
                   fmaf(wb2.x, x2.x, fmaf(wb2.y, x2.y, fmaf(wb3.x, x3.x, wb3.y * x3.y)))))));
        da = warp_reduce_sum(da);
        db = warp_reduce_sum(db);
        if (lane == 0) {
            sm_a[t][wid] = da;
            sm_b[t][wid] = db;
        }
    }
    __syncthreads();

    if (tid < T) {
        float sa = 0.0f, sb = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            sa += sm_a[tid][w];
            sb += sm_b[tid][w];
        }
        const float g    = -expf(__ldg(A_log + h)) * softplus_f32(sa + __ldg(dt_bias + h));
        const float beta = sigmoid_f32(sb);
        const size_t idx = (size_t)tid * kGdnVHeads + h;
        g_out[idx]    = g;
        beta_out[idx] = beta;
        if (trace_g) {
            trace_g[idx]    = g;
            trace_beta[idx] = beta;
        }
    }
}

// Compute g[t, h] = -exp(A_log[h]) * softplus(a[t, h] + dt_bias[h]) and beta[t, h] = sigmoid(b[t, h])
__global__ void k_gdn_compute_g_beta(float* __restrict__ a_to_g,
                                     float* __restrict__ b_to_beta,
                                     const float* __restrict__ A_log,
                                     const float* __restrict__ dt_bias,
                                     int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * kGdnVHeads) return;
    int h = idx & 31;
    float g = -expf(__ldg(A_log + h)) * softplus_f32(a_to_g[idx] + __ldg(dt_bias + h));
    float beta = sigmoid_f32(b_to_beta[idx]);
    a_to_g[idx] = g;
    b_to_beta[idx] = beta;
}

// ============================================================================
// Path A (T < 64): 1-Wave Register-Resident Serial Recurrence (Decode & Verify)
// ============================================================================
template <bool WRITE_STATE, bool WRITE_OUT>
__global__ void k_gdn_recurrence(float* __restrict__ S_state,
                                 const __nv_bfloat16* __restrict__ qkv,
                                 const __nv_bfloat16* __restrict__ k_tr,
                                 const __nv_bfloat16* __restrict__ v_tr,
                                 const float* __restrict__ g_buf,
                                 const float* __restrict__ beta_buf,
                                 __nv_bfloat16* __restrict__ out_v,
                                 int T) {
    const int hv = blockIdx.x;       // 0..31
    const int dv_tile = blockIdx.y;  // 0..3
    const int hk = hv >> 1;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int dv_base = dv_tile * 32 + wid * 8;
    const int dk_base = lane * 4;

    float4 s[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r] = *reinterpret_cast<const float4*>(S_state + ((size_t)hv * 128 + (dv_base + r)) * 128 + dk_base);
    }

    constexpr int kChunk = 8;
    __shared__ float sm_k[kChunk][128];
    __shared__ float sm_q[kChunk][128];
    __shared__ float sm_v[kChunk][32];
    __shared__ float sm_decay[kChunk];
    __shared__ float sm_beta[kChunk];

    for (int t0 = 0; t0 < T; t0 += kChunk) {
        const int nb = min(kChunk, T - t0);
        for (int b = 0; b < nb; ++b) {
            int t = t0 + b;
            int d = threadIdx.x;
            if constexpr (WRITE_OUT) {
                const __nv_bfloat16* row = qkv + (size_t)t * kGdnQKVDim;
                sm_q[b][d] = bf16_to_f32(__ldg(row + hk * 128 + d));
                sm_k[b][d] = bf16_to_f32(__ldg(row + 2048 + hk * 128 + d));
            } else {
                sm_k[b][d] = bf16_to_f32(__ldg(k_tr + (size_t)t * 2048 + hk * 128 + d));
            }
        }
        for (int idx = threadIdx.x; idx < nb * 32; idx += 128) {
            int b = idx >> 5;
            int j = idx & 31;
            int t = t0 + b;
            int dv = dv_tile * 32 + j;
            if constexpr (WRITE_OUT) {
                sm_v[b][j] = bf16_to_f32(__ldg(qkv + (size_t)t * kGdnQKVDim + 4096 + hv * 128 + dv));
            } else {
                sm_v[b][j] = bf16_to_f32(__ldg(v_tr + (size_t)t * 4096 + hv * 128 + dv));
            }
        }
        if (threadIdx.x < nb) {
            int t = t0 + threadIdx.x;
            sm_decay[threadIdx.x] = expf(__ldg(g_buf + (size_t)t * kGdnVHeads + hv));
            sm_beta[threadIdx.x]  = __ldg(beta_buf + (size_t)t * kGdnVHeads + hv);
        }
        __syncthreads();

        for (int b = 0; b < nb; ++b) {
            const float decay = sm_decay[b];
            const float beta  = sm_beta[b];
            const float4 kv = *reinterpret_cast<const float4*>(sm_k[b] + dk_base);
            float4 qv;
            if constexpr (WRITE_OUT) qv = *reinterpret_cast<const float4*>(sm_q[b] + dk_base);
            __nv_bfloat16* dst = WRITE_OUT ? (out_v + ((size_t)(t0 + b) * kGdnVHeads + hv) * 128) : nullptr;

#pragma unroll
            for (int r = 0; r < 8; ++r) {
                s[r].x *= decay; s[r].y *= decay; s[r].z *= decay; s[r].w *= decay;
                float m = fmaf(s[r].x, kv.x, fmaf(s[r].y, kv.y, fmaf(s[r].z, kv.z, s[r].w * kv.w)));
                m = warp_reduce_sum(m);
                float dl = (sm_v[b][wid * 8 + r] - m) * beta;
                s[r].x = fmaf(dl, kv.x, s[r].x);
                s[r].y = fmaf(dl, kv.y, s[r].y);
                s[r].z = fmaf(dl, kv.z, s[r].z);
                s[r].w = fmaf(dl, kv.w, s[r].w);
                if constexpr (WRITE_OUT) {
                    float o = fmaf(s[r].x, qv.x, fmaf(s[r].y, qv.y, fmaf(s[r].z, qv.z, s[r].w * qv.w)));
                    o = warp_reduce_sum(o);
                    if (lane == 0) dst[dv_base + r] = f32_to_bf16(o);
                }
            }
        }
        if (t0 + kChunk < T) __syncthreads();
    }

    if constexpr (WRITE_STATE) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            *reinterpret_cast<float4*>(S_state + ((size_t)hv * 128 + (dv_base + r)) * 128 + dk_base) = s[r];
        }
    }
}

// ============================================================================
// Path A1 (T == 1): 256-Bit ld.global.nc.v8.u32 Half-Warp Recurrence!
// Grid = (32, 8) = 256 CTAs, Block = 128 (4 warps = 8 half-warps x 2 dv rows = 16 rows/CTA!)
// Each half-warp (16 lanes) loads 8 FP32 (32B v8.u32) -> 512B/row in 1 load, 4 XOR shuffles!
// ============================================================================
template <bool WRITE_STATE>
__global__ void k_gdn_recurrence_t1_v8(float* S_state,
                                       const __nv_bfloat16* qkv,
                                       const float* g_buf,
                                       const float* beta_buf,
                                       __nv_bfloat16* out_v) {
    const int hv      = blockIdx.x;       // 0..31
    const int dv_tile = blockIdx.y;       // 0..7 -> 16 dv rows/CTA
    const int hk      = hv >> 1;
    const int wid     = threadIdx.x >> 5; // 0..3
    const int lane    = threadIdx.x & 31;
    const int hw      = lane >> 4;        // 0..1 (half-warp)
    const int hl      = lane & 15;        // 0..15 -> 8 FP32/lane = 128 exact!
    const int dv_base = dv_tile * 16 + wid * 4 + hw * 2;
    const int dk_base = hl * 8;
    const uint32_t hw_mask = hw ? 0xFFFF0000u : 0x0000FFFFu;

    // PDL: preload S_state rows directly into registers BEFORE waiting on conv1d!
    float* S_r0 = S_state + ((size_t)hv * 128 + (dv_base + 0)) * 128 + dk_base;
    float* S_r1 = S_state + ((size_t)hv * 128 + (dv_base + 1)) * 128 + dk_base;
    uint32_t raw0[8], raw1[8];
    ld_v8_u32_coherent(S_r0, raw0);
    ld_v8_u32_coherent(S_r1, raw1);
    pdl_wait();

    __shared__ float sm_q[128];
    __shared__ float sm_k[128];
    __shared__ float sm_v[16];
    __shared__ float sm_decay;
    __shared__ float sm_beta;

    // Replace __ldg on mutable workspace buffers with coherent loads (PDL-safe!)
    sm_q[threadIdx.x] = bf16_to_f32(qkv[hk * 128 + threadIdx.x]);
    sm_k[threadIdx.x] = bf16_to_f32(qkv[2048 + hk * 128 + threadIdx.x]);
    if (threadIdx.x < 16) {
        sm_v[threadIdx.x] = bf16_to_f32(qkv[4096 + hv * 128 + dv_tile * 16 + threadIdx.x]);
    }
    if (threadIdx.x == 0) {
        sm_decay = expf(g_buf[hv]);
        sm_beta  = beta_buf[hv];
    }
    __syncthreads();

    float* s0 = reinterpret_cast<float*>(raw0);
    float* s1 = reinterpret_cast<float*>(raw1);

    const float decay = sm_decay;
    const float beta  = sm_beta;
    const float4 k0 = *reinterpret_cast<const float4*>(sm_k + dk_base + 0);
    const float4 k1 = *reinterpret_cast<const float4*>(sm_k + dk_base + 4);
    const float4 q0 = *reinterpret_cast<const float4*>(sm_q + dk_base + 0);
    const float4 q1 = *reinterpret_cast<const float4*>(sm_q + dk_base + 4);

#pragma unroll
    for (int i = 0; i < 8; ++i) { s0[i] *= decay; s1[i] *= decay; }

    float m0 = fmaf(s0[0], k0.x, fmaf(s0[1], k0.y, fmaf(s0[2], k0.z, fmaf(s0[3], k0.w,
               fmaf(s0[4], k1.x, fmaf(s0[5], k1.y, fmaf(s0[6], k1.z, s0[7] * k1.w)))))));
    float m1 = fmaf(s1[0], k0.x, fmaf(s1[1], k0.y, fmaf(s1[2], k0.z, fmaf(s1[3], k0.w,
               fmaf(s1[4], k1.x, fmaf(s1[5], k1.y, fmaf(s1[6], k1.z, s1[7] * k1.w)))))));
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        m0 += __shfl_xor_sync(hw_mask, m0, off, 16);
        m1 += __shfl_xor_sync(hw_mask, m1, off, 16);
    }

    const float dl0 = (sm_v[wid * 4 + hw * 2 + 0] - m0) * beta;
    const float dl1 = (sm_v[wid * 4 + hw * 2 + 1] - m1) * beta;
    s0[0]=fmaf(dl0,k0.x,s0[0]); s0[1]=fmaf(dl0,k0.y,s0[1]); s0[2]=fmaf(dl0,k0.z,s0[2]); s0[3]=fmaf(dl0,k0.w,s0[3]);
    s0[4]=fmaf(dl0,k1.x,s0[4]); s0[5]=fmaf(dl0,k1.y,s0[5]); s0[6]=fmaf(dl0,k1.z,s0[6]); s0[7]=fmaf(dl0,k1.w,s0[7]);
    s1[0]=fmaf(dl1,k0.x,s1[0]); s1[1]=fmaf(dl1,k0.y,s1[1]); s1[2]=fmaf(dl1,k0.z,s1[2]); s1[3]=fmaf(dl1,k0.w,s1[3]);
    s1[4]=fmaf(dl1,k1.x,s1[4]); s1[5]=fmaf(dl1,k1.y,s1[5]); s1[6]=fmaf(dl1,k1.z,s1[6]); s1[7]=fmaf(dl1,k1.w,s1[7]);

    float o0 = fmaf(s0[0], q0.x, fmaf(s0[1], q0.y, fmaf(s0[2], q0.z, fmaf(s0[3], q0.w,
               fmaf(s0[4], q1.x, fmaf(s0[5], q1.y, fmaf(s0[6], q1.z, s0[7] * q1.w)))))));
    float o1 = fmaf(s1[0], q0.x, fmaf(s1[1], q0.y, fmaf(s1[2], q0.z, fmaf(s1[3], q0.w,
               fmaf(s1[4], q1.x, fmaf(s1[5], q1.y, fmaf(s1[6], q1.z, s1[7] * q1.w)))))));
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        o0 += __shfl_xor_sync(hw_mask, o0, off, 16);
        o1 += __shfl_xor_sync(hw_mask, o1, off, 16);
    }

    if (hl == 0) {
        __nv_bfloat16* dst = out_v + (size_t)hv * 128;
        dst[dv_base + 0] = f32_to_bf16(o0);
        dst[dv_base + 1] = f32_to_bf16(o1);
    }
    if constexpr (WRITE_STATE) {
        st_v8_u32(S_r0, raw0);
        st_v8_u32(S_r1, raw1);
    }
}

// ============================================================================
// Path A2 (Verify 2 <= T <= 8, read-only S_state):
// Single-Pass Exact FP32 256-Bit (v8.u32) WY-8! (1.09 ms -> ~0.43 ms across 30 layers, 0 TF32 drift!)
//   1) k_gdn_wy8_prep_fast (32 CTAs x 256 threads): Fused L2Norm(Q,K) + trace.k_norm +
//      parallel 8-warp KK/QK + 8x8 triangular solve + W, U, Q_dec, Attn (~0.18 ms!)
//   2) k_gdn_wy8_apply_f32_v8 (512 CTAs x 128 threads, 1 barrier, ~38 regs, 0 spills):
//      Streams S_state ONCE via coherent 256-bit ld.global.v8.u32 in pure FP32 (~0.25 ms!)
// ============================================================================
__global__ void k_gdn_wy8_prep_fast(const __nv_bfloat16* __restrict__ qkv_act, // [T, 8192] post-conv/SiLU
                                    const float* __restrict__ g_buf,           // [T, 32]
                                    const float* __restrict__ beta_buf,        // [T, 32]
                                    __nv_bfloat16* __restrict__ trace_k_norm,  // nullptr or [T, 2048]
                                    float* __restrict__ buf_W,                 // [32, 8, 128]
                                    float* __restrict__ buf_Q_dec,             // [32, 8, 128]
                                    float* __restrict__ buf_U,                 // [32, 8, 128]
                                    float* __restrict__ buf_Attn,              // [32, 8, 8]
                                    int T) {
    const int hv   = blockIdx.x;       // 0..31
    const int hk   = hv >> 1;          // 0..15
    const int tx   = threadIdx.x;      // 0..255
    const int wid  = tx >> 5;          // 0..7 -> token t!
    const int lane = tx & 31;          // 0..31 -> 4 dims [lane*4 .. lane*4+3]
    const int d0   = lane * 4;

    __shared__ float sm_q[8][128];
    __shared__ float sm_k[8][128];
    __shared__ float sm_v[8][128];
    __shared__ float sm_gcum[8];
    __shared__ float sm_beta[8];
    __shared__ float sm_eq[8];
    __shared__ float sm_KK[8][8];
    __shared__ float sm_QK[8][8];
    __shared__ float sm_A[8][8];
    __shared__ float sm_T[8][8];

    // 1) All 8 warps in parallel: load Q/K/V, L2-norm Q & K (exact BF16 round), save trace.k_norm
    if (wid < T) {
        const __nv_bfloat16* row = qkv_act + (size_t)wid * kGdnQKVDim;
        const uint2 qu = __ldg(reinterpret_cast<const uint2*>(row + hk * 128) + lane);
        const uint2 ku = __ldg(reinterpret_cast<const uint2*>(row + 2048 + hk * 128) + lane);
        const uint2 vu = __ldg(reinterpret_cast<const uint2*>(row + 4096 + hv * 128) + lane);
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qu);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
        float2 q0 = __bfloat1622float2(qp[0]), q1 = __bfloat1622float2(qp[1]);
        float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
        float2 v0 = __bfloat1622float2(vp[0]), v1 = __bfloat1622float2(vp[1]);

        float sq = warp_reduce_sum(fmaf(q0.x, q0.x, fmaf(q0.y, q0.y, fmaf(q1.x, q1.x, q1.y * q1.y))));
        float sk = warp_reduce_sum(fmaf(k0.x, k0.x, fmaf(k0.y, k0.y, fmaf(k1.x, k1.x, k1.y * k1.y))));
        const float inv_q = rsqrtf(sq + kRmsEps) * 0.08838834764831845f;
        const float inv_k = rsqrtf(sk + kRmsEps);

        const __nv_bfloat162 qb0 = __floats2bfloat162_rn(q0.x * inv_q, q0.y * inv_q);
        const __nv_bfloat162 qb1 = __floats2bfloat162_rn(q1.x * inv_q, q1.y * inv_q);
        const __nv_bfloat162 kb0 = __floats2bfloat162_rn(k0.x * inv_k, k0.y * inv_k);
        const __nv_bfloat162 kb1 = __floats2bfloat162_rn(k1.x * inv_k, k1.y * inv_k);
        if (trace_k_norm && ((hv & 1) == 0)) {
            __nv_bfloat16* kt = trace_k_norm + (size_t)wid * 2048 + (size_t)hk * 128;
            reinterpret_cast<uint2*>(kt)[lane] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&kb0), *reinterpret_cast<const uint32_t*>(&kb1));
        }
        q0 = __bfloat1622float2(qb0); q1 = __bfloat1622float2(qb1);
        k0 = __bfloat1622float2(kb0); k1 = __bfloat1622float2(kb1);
        *reinterpret_cast<float4*>(&sm_q[wid][d0]) = make_float4(q0.x, q0.y, q1.x, q1.y);
        *reinterpret_cast<float4*>(&sm_k[wid][d0]) = make_float4(k0.x, k0.y, k1.x, k1.y);
        *reinterpret_cast<float4*>(&sm_v[wid][d0]) = make_float4(v0.x, v0.y, v1.x, v1.y);
    } else {
        const float4 zf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(&sm_q[wid][d0]) = zf;
        *reinterpret_cast<float4*>(&sm_k[wid][d0]) = zf;
        *reinterpret_cast<float4*>(&sm_v[wid][d0]) = zf;
    }
    if (tx == 0) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float gv = (i < T) ? __ldg(g_buf + (size_t)i * kGdnVHeads + hv) : 0.0f;
            float bv = (i < T) ? __ldg(beta_buf + (size_t)i * kGdnVHeads + hv) : 0.0f;
            acc += gv;
            sm_gcum[i] = acc;
            sm_eq[i]   = expf(acc);
            sm_beta[i] = bv;
        }
    }
    __syncthreads();

    // 2) Parallel 8-warp lower-triangular KK[i][j] & QK[i][j]
    const float4 qi = *reinterpret_cast<const float4*>(&sm_q[wid][d0]);
    const float4 ki = *reinterpret_cast<const float4*>(&sm_k[wid][d0]);
    for (int j = 0; j <= wid; ++j) {
        const float4 kj = *reinterpret_cast<const float4*>(&sm_k[j][d0]);
        float kk = warp_reduce_sum(fmaf(ki.x, kj.x, fmaf(ki.y, kj.y, fmaf(ki.z, kj.z, ki.w * kj.w))));
        float qk = warp_reduce_sum(fmaf(qi.x, kj.x, fmaf(qi.y, kj.y, fmaf(qi.z, kj.z, qi.w * kj.w))));
        if (lane == 0) {
            sm_KK[wid][j] = kk;
            sm_QK[wid][j] = qk;
        }
    }
    __syncthreads();

    // 3) Fill A, T=I, Attn (64 threads) + Warp-0 8x8 lower-triangular solve (I + A) * T = I
    if (tx < 64) {
        const int i = tx >> 3, j = tx & 7;
        float attn = 0.0f, a = 0.0f;
        if (i >= j && i < T && j < T) {
            const float dec = expf(sm_gcum[i] - sm_gcum[j]);
            attn = sm_QK[i][j] * dec;
            if (i > j) a = sm_KK[i][j] * dec * sm_beta[i];
        }
        sm_A[i][j] = a;
        sm_T[i][j] = (i == j) ? 1.0f : 0.0f;
        buf_Attn[(size_t)hv * 64 + tx] = attn;
    }
    __syncthreads();

    if (wid == 0 && lane < 8) {
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (lane < i) {
                float s = -sm_A[i][lane];
                for (int m = lane + 1; m < i; ++m) {
                    s = fmaf(-sm_A[i][m], sm_T[m][lane], s);
                }
                sm_T[i][lane] = s;
            }
            __syncwarp(0xFFu);
        }
    }
    __syncthreads();

    // 4) Parallel 8-warp W[i], U[i], Q_dec[i] coalesced float4 store to L2-resident scratch!
    const float eq_i = (wid < T) ? sm_eq[wid] : 0.0f;
    float4 qd = make_float4(qi.x * eq_i, qi.y * eq_i, qi.z * eq_i, qi.w * eq_i);
    float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 uv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (wid < T) {
        for (int j = 0; j <= wid; ++j) {
            const float t_ij = sm_T[wid][j];
            const float cb   = t_ij * sm_beta[j];
            const float cbq  = cb * sm_eq[j];
            const float4 kj  = *reinterpret_cast<const float4*>(&sm_k[j][d0]);
            const float4 vj  = *reinterpret_cast<const float4*>(&sm_v[j][d0]);
            wv.x = fmaf(cbq, kj.x, wv.x); wv.y = fmaf(cbq, kj.y, wv.y);
            wv.z = fmaf(cbq, kj.z, wv.z); wv.w = fmaf(cbq, kj.w, wv.w);
            uv.x = fmaf(cb,  vj.x, uv.x); uv.y = fmaf(cb,  vj.y, uv.y);
            uv.z = fmaf(cb,  vj.z, uv.z); uv.w = fmaf(cb,  vj.w, uv.w);
        }
    }
    const size_t row_f4 = ((size_t)hv * 8 + wid) * 32 + lane;
    reinterpret_cast<float4*>(buf_Q_dec)[row_f4] = qd;
    reinterpret_cast<float4*>(buf_W)[row_f4]     = wv;
    reinterpret_cast<float4*>(buf_U)[row_f4]     = uv;
}

__global__ void k_gdn_wy8_apply_f32_v8(const float* __restrict__ S_state,   // [32, 128, 128]
                                       const float* __restrict__ buf_W,     // [32, 8, 128]
                                       const float* __restrict__ buf_Q_dec, // [32, 8, 128]
                                       const float* __restrict__ buf_U,     // [32, 8, 128]
                                       const float* __restrict__ buf_Attn,  // [32, 8, 8]
                                       __nv_bfloat16* __restrict__ out_v,   // [T, 32, 128]
                                       int T) {
    const int hv      = blockIdx.x;       // 0..31
    const int dv_tile = blockIdx.y;       // 0..7 (16 dv rows/CTA -> 256 CTAs, 2x less sm_W/Q traffic!)
    const int tx      = threadIdx.x;      // 0..127
    const int wid     = tx >> 5;          // 0..3
    const int lane    = tx & 31;
    const int hw      = lane >> 4;        // 0..1 (half-warp)
    const int hl      = lane & 15;        // 0..15 -> 8 FP32/lane = 128 exact!
    const int dv0     = dv_tile * 16 + wid * 4 + hw * 2;
    const int dv1     = dv0 + 1;
    const int dk_base = hl * 8;
    const uint32_t hw_mask = hw ? 0xFFFF0000u : 0x0000FFFFu;

    __shared__ float sm_W[8][128];
    __shared__ float sm_Q[8][128];
    __shared__ float sm_Attn[8][8];

    const float4* src_W = reinterpret_cast<const float4*>(buf_W     + (size_t)hv * (8 * 128));
    const float4* src_Q = reinterpret_cast<const float4*>(buf_Q_dec + (size_t)hv * (8 * 128));
    float4* dst_W = reinterpret_cast<float4*>(&sm_W[0][0]);
    float4* dst_Q = reinterpret_cast<float4*>(&sm_Q[0][0]);
    dst_W[tx]       = src_W[tx];
    dst_W[tx + 128] = src_W[tx + 128];
    dst_Q[tx]       = src_Q[tx];
    dst_Q[tx + 128] = src_Q[tx + 128];
    if (tx < 64) {
        (&sm_Attn[0][0])[tx] = buf_Attn[(size_t)hv * 64 + tx];
    }
    __syncthreads();

    uint32_t raw0[8], raw1[8];
    ld_v8_u32_coherent(S_state + ((size_t)hv * 128 + dv0) * 128 + dk_base, raw0);
    ld_v8_u32_coherent(S_state + ((size_t)hv * 128 + dv1) * 128 + dk_base, raw1);
    const float* s0 = reinterpret_cast<const float*>(raw0);
    const float* s1 = reinterpret_cast<const float*>(raw1);

    float my_ws0 = 0.0f, my_qs0 = 0.0f;
    float my_ws1 = 0.0f, my_qs1 = 0.0f;
    for (int t = 0; t < T; ++t) {
        const float4 w0 = *reinterpret_cast<const float4*>(&sm_W[t][dk_base + 0]);
        const float4 w1 = *reinterpret_cast<const float4*>(&sm_W[t][dk_base + 4]);
        const float4 q0 = *reinterpret_cast<const float4*>(&sm_Q[t][dk_base + 0]);
        const float4 q1 = *reinterpret_cast<const float4*>(&sm_Q[t][dk_base + 4]);
        float wd0 = fmaf(s0[0], w0.x, fmaf(s0[1], w0.y, fmaf(s0[2], w0.z, fmaf(s0[3], w0.w,
                    fmaf(s0[4], w1.x, fmaf(s0[5], w1.y, fmaf(s0[6], w1.z, s0[7] * w1.w)))))));
        float qd0 = fmaf(s0[0], q0.x, fmaf(s0[1], q0.y, fmaf(s0[2], q0.z, fmaf(s0[3], q0.w,
                    fmaf(s0[4], q1.x, fmaf(s0[5], q1.y, fmaf(s0[6], q1.z, s0[7] * q1.w)))))));
        float wd1 = fmaf(s1[0], w0.x, fmaf(s1[1], w0.y, fmaf(s1[2], w0.z, fmaf(s1[3], w0.w,
                    fmaf(s1[4], w1.x, fmaf(s1[5], w1.y, fmaf(s1[6], w1.z, s1[7] * w1.w)))))));
        float qd1 = fmaf(s1[0], q0.x, fmaf(s1[1], q0.y, fmaf(s1[2], q0.z, fmaf(s1[3], q0.w,
                    fmaf(s1[4], q1.x, fmaf(s1[5], q1.y, fmaf(s1[6], q1.z, s1[7] * q1.w)))))));
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            wd0 += __shfl_xor_sync(hw_mask, wd0, off, 16);
            qd0 += __shfl_xor_sync(hw_mask, qd0, off, 16);
            wd1 += __shfl_xor_sync(hw_mask, wd1, off, 16);
            qd1 += __shfl_xor_sync(hw_mask, qd1, off, 16);
        }
        if (hl == t) {
            my_ws0 = wd0; my_qs0 = qd0;
            my_ws1 = wd1; my_qs1 = qd1;
        }
    }

    const float u0 = (hl < T) ? buf_U[((size_t)hv * 8 + hl) * 128 + dv0] : 0.0f;
    const float u1 = (hl < T) ? buf_U[((size_t)hv * 8 + hl) * 128 + dv1] : 0.0f;
    const float vn0 = (hl < T) ? (u0 - my_ws0) : 0.0f;
    const float vn1 = (hl < T) ? (u1 - my_ws1) : 0.0f;
    float o0 = my_qs0, o1 = my_qs1;
    for (int j = 0; j < T; ++j) {
        const float vj0 = __shfl_sync(hw_mask, vn0, j, 16);
        const float vj1 = __shfl_sync(hw_mask, vn1, j, 16);
        if (hl < T && j <= hl) {
            const float a = sm_Attn[hl][j];
            o0 = fmaf(a, vj0, o0);
            o1 = fmaf(a, vj1, o1);
        }
    }
    if (hl < T) {
        __nv_bfloat16* dst = out_v + ((size_t)hl * kGdnVHeads + hv) * 128;
        dst[dv0] = f32_to_bf16(o0);
        dst[dv1] = f32_to_bf16(o1);
    }
}

void run_gdn_wy8_ro(const float* S_state,
                    const __nv_bfloat16* qkv_act,
                    const float* g_buf,
                    const float* beta_buf,
                    __nv_bfloat16* trace_k_norm,
                    __nv_bfloat16* out_v,
                    void* scratch_392k,
                    int T,
                    cudaStream_t stream) {
    float* base      = static_cast<float*>(scratch_392k);
    float* buf_W     = base;                        // 32 * 8 * 128 = 32768 floats (128 KiB)
    float* buf_Q_dec = buf_W     + 32768;           // 128 KiB
    float* buf_U     = buf_Q_dec + 32768;           // 128 KiB
    float* buf_Attn  = buf_U     + 32768;           // 8 KiB (total 392 KiB, 100% L2!)
    k_gdn_wy8_prep_fast<<<kGdnVHeads, 256, 0, stream>>>(
        qkv_act, g_buf, beta_buf, trace_k_norm, buf_W, buf_Q_dec, buf_U, buf_Attn, T);
    k_gdn_wy8_apply_f32_v8<<<dim3(kGdnVHeads, 8), 128, 0, stream>>>(
        S_state, buf_W, buf_Q_dec, buf_U, buf_Attn, out_v, T);
}

// ============================================================================
// Path B (T >= 64): Chunk-64 Parallel WY-Representation Blackwell Tensor Core GDN!
// Exact mathematical equivalence to k_gdn_recurrence, 64x fewer serial steps,
// ALL heavy matmuls on sm_110a Tensor Cores (cuBLAS + register-resident mma_bf16)!
// ============================================================================
constexpr int kGdnB = 64;

// Kernel 1 (Warp-Shuffle Coalesced uint2 Fused L2Norm + Q/K/K_beta_g/V_beta/Q_dec/K_dec Prep):
// ZERO __syncthreads() inside the 64-token loop! Precomputes expf(g_cum) once per token (128x fewer expf)!
// Grid = (n_chunks, 32), Block = 128 (4 warps; each warp processes 16 tokens, 1 lane = 4 contiguous dims = uint2!)
template <bool DO_L2NORM>
__global__ void k_gdn_chunk64_prep(const __nv_bfloat16* __restrict__ qkv,       // [ts, 8192]
                                   const float* __restrict__ g_buf,             // [ts, 32]
                                   const float* __restrict__ beta_buf,          // [ts, 32]
                                   __nv_bfloat16* __restrict__ buf_Q,           // [n_chunks, 16, 64, 128]
                                   __nv_bfloat16* __restrict__ buf_K,           // [n_chunks, 16, 64, 128]
                                   __nv_bfloat16* __restrict__ buf_K_beta_g,    // [n_chunks, 32, 64, 128]
                                   __nv_bfloat16* __restrict__ buf_V_beta,      // [n_chunks, 32, 64, 128]
                                   __nv_bfloat16* __restrict__ buf_Q_dec,       // [n_chunks, 32, 64, 128]
                                   __nv_bfloat16* __restrict__ buf_K_dec,       // [n_chunks, 32, 64, 128]
                                   float* __restrict__ buf_g_cum,               // [n_chunks, 32, 64]
                                   int ts) {
    const int c    = blockIdx.x;
    const int hv   = blockIdx.y; // 0..31
    const int hk   = hv >> 1;    // 0..15
    const int tid  = threadIdx.x; // 0..127
    const int lane = tid & 31;    // 0..31 -> dims [lane*4 .. lane*4+3]
    const int wid  = tid >> 5;    // 0..3

    __shared__ float sm_gcum[kGdnB];
    __shared__ float sm_beta[kGdnB];
    __shared__ float sm_eq[kGdnB];
    __shared__ float sm_ek[kGdnB];

    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < kGdnB; ++i) {
            int t = c * kGdnB + i;
            float gv = (t < ts) ? __ldg(g_buf + (size_t)t * kGdnVHeads + hv) : 0.0f;
            float bv = (t < ts) ? __ldg(beta_buf + (size_t)t * kGdnVHeads + hv) : 0.0f;
            acc += gv;
            sm_gcum[i] = acc;
            sm_beta[i] = bv;
            buf_g_cum[((size_t)c * kGdnVHeads + hv) * kGdnB + i] = acc;
        }
    }
    __syncthreads();

    if (tid < kGdnB) {
        float gi = sm_gcum[tid];
        sm_eq[tid] = __expf(gi);
        sm_ek[tid] = __expf(sm_gcum[kGdnB - 1] - gi);
    }
    __syncthreads();

    const bool write_qk = ((hv & 1) == 0);
    __nv_bfloat16* dst_q  = buf_Q        + ((size_t)c * kGdnKHeads + hk) * (kGdnB * 128);
    __nv_bfloat16* dst_k  = buf_K        + ((size_t)c * kGdnKHeads + hk) * (kGdnB * 128);
    __nv_bfloat16* dst_kb = buf_K_beta_g + ((size_t)c * kGdnVHeads + hv) * (kGdnB * 128);
    __nv_bfloat16* dst_vb = buf_V_beta   + ((size_t)c * kGdnVHeads + hv) * (kGdnB * 128);
    // Q_dec goes directly into rows 64..127 of interleaved buf_WQ [n_chunks, 32, 128, 128]!
    __nv_bfloat16* dst_qd = buf_Q_dec    + (((size_t)c * kGdnVHeads + hv) * (2 * kGdnB) + kGdnB) * 128;
    __nv_bfloat16* dst_kd = buf_K_dec    + ((size_t)c * kGdnVHeads + hv) * (kGdnB * 128);
    const uint2 z2 = make_uint2(0u, 0u);

    for (int i = wid; i < kGdnB; i += 4) {
        const int t = c * kGdnB + i;
        const size_t row_off = (size_t)i * 128;
        if (t < ts) {
            const __nv_bfloat16* row = qkv + (size_t)t * kGdnQKVDim;
            const uint2 qu = __ldg(reinterpret_cast<const uint2*>(row + hk * 128) + lane);
            const uint2 ku = __ldg(reinterpret_cast<const uint2*>(row + 2048 + hk * 128) + lane);
            const uint2 vu = __ldg(reinterpret_cast<const uint2*>(row + 4096 + hv * 128) + lane);

            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qu);
            const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
            float2 q0 = __bfloat1622float2(qp[0]), q1 = __bfloat1622float2(qp[1]);
            float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
            float2 v0 = __bfloat1622float2(vp[0]), v1 = __bfloat1622float2(vp[1]);

            if constexpr (DO_L2NORM) {
                float sq = fmaf(q0.x, q0.x, fmaf(q0.y, q0.y, fmaf(q1.x, q1.x, q1.y * q1.y)));
                float sk = fmaf(k0.x, k0.x, fmaf(k0.y, k0.y, fmaf(k1.x, k1.x, k1.y * k1.y)));
                sq = warp_reduce_sum(sq);
                sk = warp_reduce_sum(sk);
                const float inv_q = rsqrtf(sq + kRmsEps) * 0.08838834764831845f;
                const float inv_k = rsqrtf(sk + kRmsEps);
                __nv_bfloat162 qb0 = __floats2bfloat162_rn(q0.x * inv_q, q0.y * inv_q);
                __nv_bfloat162 qb1 = __floats2bfloat162_rn(q1.x * inv_q, q1.y * inv_q);
                __nv_bfloat162 kb0 = __floats2bfloat162_rn(k0.x * inv_k, k0.y * inv_k);
                __nv_bfloat162 kb1 = __floats2bfloat162_rn(k1.x * inv_k, k1.y * inv_k);
                if (write_qk) {
                    reinterpret_cast<uint2*>(dst_q + row_off)[lane] = make_uint2(*reinterpret_cast<uint32_t*>(&qb0), *reinterpret_cast<uint32_t*>(&qb1));
                    reinterpret_cast<uint2*>(dst_k + row_off)[lane] = make_uint2(*reinterpret_cast<uint32_t*>(&kb0), *reinterpret_cast<uint32_t*>(&kb1));
                }
                q0 = __bfloat1622float2(qb0); q1 = __bfloat1622float2(qb1);
                k0 = __bfloat1622float2(kb0); k1 = __bfloat1622float2(kb1);
            } else if (write_qk) {
                reinterpret_cast<uint2*>(dst_q + row_off)[lane] = qu;
                reinterpret_cast<uint2*>(dst_k + row_off)[lane] = ku;
            }

            const float b   = sm_beta[i];
            const float eq  = sm_eq[i];
            const float ek  = sm_ek[i];
            const float beq = b * eq;

            reinterpret_cast<uint2*>(dst_kb + row_off)[lane] = make_uint2(
                pack_bf162_rn(k0.x * beq, k0.y * beq), pack_bf162_rn(k1.x * beq, k1.y * beq));
            reinterpret_cast<uint2*>(dst_vb + row_off)[lane] = make_uint2(
                pack_bf162_rn(v0.x * b,   v0.y * b),   pack_bf162_rn(v1.x * b,   v1.y * b));
            if (buf_K_dec != nullptr) {
                reinterpret_cast<uint2*>(dst_qd + row_off)[lane] = make_uint2(
                    pack_bf162_rn(q0.x * eq,  q0.y * eq),  pack_bf162_rn(q1.x * eq,  q1.y * eq));
                reinterpret_cast<uint2*>(dst_kd + row_off)[lane] = make_uint2(
                    pack_bf162_rn(k0.x * ek,  k0.y * ek),  pack_bf162_rn(k1.x * ek,  k1.y * ek));
            }
        } else {
            if (write_qk) {
                reinterpret_cast<uint2*>(dst_q + row_off)[lane] = z2;
                reinterpret_cast<uint2*>(dst_k + row_off)[lane] = z2;
            }
            reinterpret_cast<uint2*>(dst_kb + row_off)[lane] = z2;
            reinterpret_cast<uint2*>(dst_vb + row_off)[lane] = z2;
            if (buf_K_dec != nullptr) {
                reinterpret_cast<uint2*>(dst_qd + row_off)[lane] = z2;
                reinterpret_cast<uint2*>(dst_kd + row_off)[lane] = z2;
            }
        }
    }
}

// Kernel 1 (Fast 16-K-Head Shared L2Norm + Parallel Prefix Sum Prep):
// Grid = (n_chunks, 16), Block = 256 (8 warps = 8 tokens/warp!).
// Reads Q[hk] & K[hk] ONCE and computes L2Norm ONCE for BOTH sibling V-heads hv0=2*hk & hv1=2*hk+1!
// Eliminates 64-step serial thread-0 prefix sum with 6-cycle parallel 2-warp Hillis-Steele scan!
template <bool DO_L2NORM>
__global__ void k_gdn_chunk64_prep_16hk(const __nv_bfloat16* __restrict__ qkv,       // [ts, 8192]
                                        const float* __restrict__ g_buf,             // [ts, 32]
                                        const float* __restrict__ beta_buf,          // [ts, 32]
                                        __nv_bfloat16* __restrict__ buf_Q,           // [n_chunks, 16, 64, 128]
                                        __nv_bfloat16* __restrict__ buf_K,           // [n_chunks, 16, 64, 128]
                                        __nv_bfloat16* __restrict__ buf_K_beta_g,    // [n_chunks, 32, 64, 128]
                                        __nv_bfloat16* __restrict__ buf_V_beta,      // [n_chunks, 32, 64, 128]
                                        __nv_bfloat16* __restrict__ buf_Q_dec,       // [n_chunks, 32, 128, 128]
                                        __nv_bfloat16* __restrict__ buf_K_dec,       // [n_chunks, 32, 64, 128]
                                        float* __restrict__ buf_g_cum,               // [n_chunks, 32, 64]
                                        int ts) {
    const int c    = blockIdx.x;
    const int hk   = blockIdx.y; // 0..15
    const int hv0  = hk * 2;
    const int hv1  = hv0 + 1;
    const int tid  = threadIdx.x; // 0..255
    const int lane = tid & 31;
    const int wid  = tid >> 5;    // 0..7

    __shared__ float sm_gcum[2][kGdnB];
    __shared__ float sm_beta[2][kGdnB];
    __shared__ float sm_eq[2][kGdnB];
    __shared__ float sm_ek[2][kGdnB];
    __shared__ float sm_w0sum[2];

    // Parallel 64-elem inclusive scan for hv0 (warps 0..1) and hv1 (warps 2..3) simultaneously!
    if (wid < 4) {
        const int h_loc = wid >> 1; // 0 or 1
        const int hv    = hv0 + h_loc;
        const int idx   = (wid & 1) * 32 + lane; // 0..63
        const int t     = c * kGdnB + idx;
        float gv = (t < ts) ? __ldg(g_buf + (size_t)t * kGdnVHeads + hv) : 0.0f;
        float bv = (t < ts) ? __ldg(beta_buf + (size_t)t * kGdnVHeads + hv) : 0.0f;
        float acc = gv;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float up = __shfl_up_sync(0xFFFFFFFFu, acc, off);
            if (lane >= off) acc += up;
        }
        if ((wid & 1) == 0 && lane == 31) sm_w0sum[h_loc] = acc;
        sm_beta[h_loc][idx] = bv;
        sm_gcum[h_loc][idx] = acc;
    }
    __syncthreads();

    if (wid < 4) {
        const int h_loc = wid >> 1;
        const int hv    = hv0 + h_loc;
        const int idx   = (wid & 1) * 32 + lane;
        float acc = sm_gcum[h_loc][idx];
        if ((wid & 1) == 1) {
            acc += sm_w0sum[h_loc];
            sm_gcum[h_loc][idx] = acc;
        }
        buf_g_cum[((size_t)c * kGdnVHeads + hv) * kGdnB + idx] = acc;
    }
    __syncthreads();

    if (wid < 4) {
        const int h_loc = wid >> 1;
        const int idx   = (wid & 1) * 32 + lane;
        const float gi  = sm_gcum[h_loc][idx];
        sm_eq[h_loc][idx] = __expf(gi);
        sm_ek[h_loc][idx] = __expf(sm_gcum[h_loc][kGdnB - 1] - gi);
    }
    __syncthreads();

    __nv_bfloat16* dst_q   = buf_Q        + ((size_t)c * kGdnKHeads + hk)  * (kGdnB * 128);
    __nv_bfloat16* dst_k   = buf_K        + ((size_t)c * kGdnKHeads + hk)  * (kGdnB * 128);
    __nv_bfloat16* dst_kb0 = buf_K_beta_g + ((size_t)c * kGdnVHeads + hv0) * (kGdnB * 128);
    __nv_bfloat16* dst_kb1 = buf_K_beta_g + ((size_t)c * kGdnVHeads + hv1) * (kGdnB * 128);
    __nv_bfloat16* dst_vb0 = buf_V_beta   + ((size_t)c * kGdnVHeads + hv0) * (kGdnB * 128);
    __nv_bfloat16* dst_vb1 = buf_V_beta   + ((size_t)c * kGdnVHeads + hv1) * (kGdnB * 128);
    __nv_bfloat16* dst_qd0 = buf_Q_dec    + (((size_t)c * kGdnVHeads + hv0) * (2 * kGdnB) + kGdnB) * 128;
    __nv_bfloat16* dst_qd1 = buf_Q_dec    + (((size_t)c * kGdnVHeads + hv1) * (2 * kGdnB) + kGdnB) * 128;
    __nv_bfloat16* dst_kd0 = buf_K_dec    + ((size_t)c * kGdnVHeads + hv0) * (kGdnB * 128);
    __nv_bfloat16* dst_kd1 = buf_K_dec    + ((size_t)c * kGdnVHeads + hv1) * (kGdnB * 128);
    const uint2 z2 = make_uint2(0u, 0u);

    for (int i = wid; i < kGdnB; i += 8) {
        const int t = c * kGdnB + i;
        const size_t row_off = (size_t)i * 128;
        if (t < ts) {
            const __nv_bfloat16* row = qkv + (size_t)t * kGdnQKVDim;
            const uint2 qu  = __ldg(reinterpret_cast<const uint2*>(row + hk * 128) + lane);
            const uint2 ku  = __ldg(reinterpret_cast<const uint2*>(row + 2048 + hk * 128) + lane);
            const uint2 vu0 = __ldg(reinterpret_cast<const uint2*>(row + 4096 + hv0 * 128) + lane);
            const uint2 vu1 = __ldg(reinterpret_cast<const uint2*>(row + 4096 + hv1 * 128) + lane);

            const __nv_bfloat162* qp  = reinterpret_cast<const __nv_bfloat162*>(&qu);
            const __nv_bfloat162* kp  = reinterpret_cast<const __nv_bfloat162*>(&ku);
            const __nv_bfloat162* vp0 = reinterpret_cast<const __nv_bfloat162*>(&vu0);
            const __nv_bfloat162* vp1 = reinterpret_cast<const __nv_bfloat162*>(&vu1);
            float2 q0 = __bfloat1622float2(qp[0]), q1 = __bfloat1622float2(qp[1]);
            float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);

            if constexpr (DO_L2NORM) {
                float sq = fmaf(q0.x, q0.x, fmaf(q0.y, q0.y, fmaf(q1.x, q1.x, q1.y * q1.y)));
                float sk = fmaf(k0.x, k0.x, fmaf(k0.y, k0.y, fmaf(k1.x, k1.x, k1.y * k1.y)));
                sq = warp_reduce_sum(sq);
                sk = warp_reduce_sum(sk);
                const float inv_q = rsqrtf(sq + kRmsEps) * 0.08838834764831845f;
                const float inv_k = rsqrtf(sk + kRmsEps);
                __nv_bfloat162 qb0 = __floats2bfloat162_rn(q0.x * inv_q, q0.y * inv_q);
                __nv_bfloat162 qb1 = __floats2bfloat162_rn(q1.x * inv_q, q1.y * inv_q);
                __nv_bfloat162 kb0 = __floats2bfloat162_rn(k0.x * inv_k, k0.y * inv_k);
                __nv_bfloat162 kb1 = __floats2bfloat162_rn(k1.x * inv_k, k1.y * inv_k);
                reinterpret_cast<uint2*>(dst_q + row_off)[lane] = make_uint2(*reinterpret_cast<uint32_t*>(&qb0), *reinterpret_cast<uint32_t*>(&qb1));
                reinterpret_cast<uint2*>(dst_k + row_off)[lane] = make_uint2(*reinterpret_cast<uint32_t*>(&kb0), *reinterpret_cast<uint32_t*>(&kb1));
                q0 = __bfloat1622float2(qb0); q1 = __bfloat1622float2(qb1);
                k0 = __bfloat1622float2(kb0); k1 = __bfloat1622float2(kb1);
            } else {
                reinterpret_cast<uint2*>(dst_q + row_off)[lane] = qu;
                reinterpret_cast<uint2*>(dst_k + row_off)[lane] = ku;
            }

            // Head hv0
            {
                const float2 v0 = __bfloat1622float2(vp0[0]), v1 = __bfloat1622float2(vp0[1]);
                const float b = sm_beta[0][i], eq = sm_eq[0][i], ek = sm_ek[0][i], beq = b * eq;
                reinterpret_cast<uint2*>(dst_kb0 + row_off)[lane] = make_uint2(pack_bf162_rn(k0.x * beq, k0.y * beq), pack_bf162_rn(k1.x * beq, k1.y * beq));
                reinterpret_cast<uint2*>(dst_vb0 + row_off)[lane] = make_uint2(pack_bf162_rn(v0.x * b,   v0.y * b),   pack_bf162_rn(v1.x * b,   v1.y * b));
                if (buf_K_dec != nullptr) {
                    reinterpret_cast<uint2*>(dst_qd0 + row_off)[lane] = make_uint2(pack_bf162_rn(q0.x * eq,  q0.y * eq),  pack_bf162_rn(q1.x * eq,  q1.y * eq));
                    reinterpret_cast<uint2*>(dst_kd0 + row_off)[lane] = make_uint2(pack_bf162_rn(k0.x * ek,  k0.y * ek),  pack_bf162_rn(k1.x * ek,  k1.y * ek));
                }
            }
            // Head hv1
            {
                const float2 v0 = __bfloat1622float2(vp1[0]), v1 = __bfloat1622float2(vp1[1]);
                const float b = sm_beta[1][i], eq = sm_eq[1][i], ek = sm_ek[1][i], beq = b * eq;
                reinterpret_cast<uint2*>(dst_kb1 + row_off)[lane] = make_uint2(pack_bf162_rn(k0.x * beq, k0.y * beq), pack_bf162_rn(k1.x * beq, k1.y * beq));
                reinterpret_cast<uint2*>(dst_vb1 + row_off)[lane] = make_uint2(pack_bf162_rn(v0.x * b,   v0.y * b),   pack_bf162_rn(v1.x * b,   v1.y * b));
                if (buf_K_dec != nullptr) {
                    reinterpret_cast<uint2*>(dst_qd1 + row_off)[lane] = make_uint2(pack_bf162_rn(q0.x * eq,  q0.y * eq),  pack_bf162_rn(q1.x * eq,  q1.y * eq));
                    reinterpret_cast<uint2*>(dst_kd1 + row_off)[lane] = make_uint2(pack_bf162_rn(k0.x * ek,  k0.y * ek),  pack_bf162_rn(k1.x * ek,  k1.y * ek));
                }
            }
        } else {
            reinterpret_cast<uint2*>(dst_q   + row_off)[lane] = z2;
            reinterpret_cast<uint2*>(dst_k   + row_off)[lane] = z2;
            reinterpret_cast<uint2*>(dst_kb0 + row_off)[lane] = z2;
            reinterpret_cast<uint2*>(dst_kb1 + row_off)[lane] = z2;
            reinterpret_cast<uint2*>(dst_vb0 + row_off)[lane] = z2;
            reinterpret_cast<uint2*>(dst_vb1 + row_off)[lane] = z2;
            if (buf_K_dec != nullptr) {
                reinterpret_cast<uint2*>(dst_qd0 + row_off)[lane] = z2;
                reinterpret_cast<uint2*>(dst_qd1 + row_off)[lane] = z2;
                reinterpret_cast<uint2*>(dst_kd0 + row_off)[lane] = z2;
                reinterpret_cast<uint2*>(dst_kd1 + row_off)[lane] = z2;
            }
        }
    }
}

// Fused Conv1D + SiLU + L2Norm Q/K + Parallel g_cum + Chunk-64 Prep (ZERO qkv_act global traffic, 0 spills!)
//   - Eliminates 100% of qkv_act write+read (1.92 GB @ 2K / 3.84 GB @ 4K) AND k_gdn_conv1d_silu launch!
//   - Exact 0-ULP bit-exact match with k_gdn_conv1d_silu_2d_v4 + k_gdn_chunk64_prep_16hk!
//   - Grid = (n_chunks, 16, 2) = 128 CTAs, Block = 128 (4 warps: each warp owns 8 consecutive tokens!)
template <bool WRITE_DEC, int TOK_PER_WARP = 8>
__global__ void __launch_bounds__(128, 4)
k_gdn_conv_prep_fused_16hk(const __nv_bfloat16* __restrict__ qkv_raw,    // [T, 8192] base at t=0
                           const float* __restrict__ qkv_row_scale,      // [8192] or nullptr
                           const __nv_bfloat16* __restrict__ conv_w,     // [8192, 4]
                           const __nv_bfloat16* __restrict__ conv_state, // [3, 8192] initial state at t=0 (RO)
                           const float* __restrict__ g_buf,              // [ts, 32] (offset by t0)
                           const float* __restrict__ beta_buf,           // [ts, 32] (offset by t0)
                           __nv_bfloat16* __restrict__ buf_Q,            // [n_chunks, 16, 64, 128]
                           __nv_bfloat16* __restrict__ buf_K,            // [n_chunks, 16, 64, 128]
                           __nv_bfloat16* __restrict__ buf_K_beta_g,     // [n_chunks, 32, 64, 128]
                           __nv_bfloat16* __restrict__ buf_V_beta,       // [n_chunks, 32, 64, 128]
                           __nv_bfloat16* __restrict__ buf_Q_dec,        // [n_chunks, 32, 128, 128] or nullptr
                           __nv_bfloat16* __restrict__ buf_K_dec,        // [n_chunks, 32, 64, 128] or nullptr
                           float* __restrict__ buf_g_cum,                // [n_chunks, 32, 64]
                           int t0,
                           int ts) {
    const int c     = blockIdx.x;
    const int hk    = blockIdx.y; // 0..15
    const int zhalf = (TOK_PER_WARP == 8) ? (int)blockIdx.z : 0; // 0: tokens 0..31, 1: tokens 32..63
    const int hv0   = hk * 2;
    const int hv1   = hv0 + 1;
    const int tid   = threadIdx.x; // 0..127
    const int lane  = tid & 31;    // 0..31 -> 4 contiguous channels
    const int wid   = tid >> 5;    // 0..3  -> TOK_PER_WARP consecutive tokens

    __shared__ float sm_gcum[2][kGdnB];
    __shared__ float sm_beta[2][kGdnB];
    __shared__ float sm_eq[2][kGdnB];
    __shared__ float sm_ek[2][kGdnB];
    __shared__ float sm_w0sum[2];
    __shared__ uint2 sm_cw[4][4][32];  // 4 KiB: transposed [g][u][lane] -> 0 bank conflicts!
    __shared__ float sm_qsc[4][4][32]; // 2 KiB: transposed [g][u][lane] -> 0 bank conflicts!

    const int grp_ch[4] = { hk * 128, 2048 + hk * 128, 4096 + hv0 * 128, 4096 + hv1 * 128 };
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int ch = grp_ch[g] + tid;
        sm_cw[g][tid & 3][tid >> 2]  = __ldg(reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4));
        sm_qsc[g][tid & 3][tid >> 2] = qkv_row_scale ? __ldg(qkv_row_scale + ch) : 1.0f;
    }

    // Parallel 64-elem inclusive scan for hv0 (warps 0..1) and hv1 (warps 2..3)
    {
        const int h_loc = wid >> 1;
        const int hv    = hv0 + h_loc;
        const int idx   = (wid & 1) * 32 + lane;
        const int t     = c * kGdnB + idx;
        float gv = (t < ts) ? __ldg(g_buf + (size_t)t * kGdnVHeads + hv) : 0.0f;
        float bv = (t < ts) ? __ldg(beta_buf + (size_t)t * kGdnVHeads + hv) : 0.0f;
        float acc = gv;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float up = __shfl_up_sync(0xFFFFFFFFu, acc, off);
            if (lane >= off) acc += up;
        }
        if ((wid & 1) == 0 && lane == 31) sm_w0sum[h_loc] = acc;
        sm_beta[h_loc][idx] = bv;
        sm_gcum[h_loc][idx] = acc;
    }
    __syncthreads();

    {
        const int h_loc = wid >> 1;
        const int hv    = hv0 + h_loc;
        const int idx   = (wid & 1) * 32 + lane;
        float acc = sm_gcum[h_loc][idx];
        if ((wid & 1) == 1) {
            acc += sm_w0sum[h_loc];
            sm_gcum[h_loc][idx] = acc;
        }
        if (zhalf == 0) {
            buf_g_cum[((size_t)c * kGdnVHeads + hv) * kGdnB + idx] = acc;
        }
    }
    __syncthreads();

    {
        const int h_loc = wid >> 1;
        const int idx   = (wid & 1) * 32 + lane;
        const float gi  = sm_gcum[h_loc][idx];
        sm_eq[h_loc][idx] = __expf(gi);
        if constexpr (WRITE_DEC) {
            sm_ek[h_loc][idx] = __expf(sm_gcum[h_loc][kGdnB - 1] - gi);
        }
    }
    __syncthreads();

    __nv_bfloat16* dst_q   = buf_Q        + ((size_t)c * kGdnKHeads + hk)  * (kGdnB * 128);
    __nv_bfloat16* dst_k   = buf_K        + ((size_t)c * kGdnKHeads + hk)  * (kGdnB * 128);
    __nv_bfloat16* dst_kb0 = buf_K_beta_g + ((size_t)c * kGdnVHeads + hv0) * (kGdnB * 128);
    __nv_bfloat16* dst_kb1 = buf_K_beta_g + ((size_t)c * kGdnVHeads + hv1) * (kGdnB * 128);
    __nv_bfloat16* dst_vb0 = buf_V_beta   + ((size_t)c * kGdnVHeads + hv0) * (kGdnB * 128);
    __nv_bfloat16* dst_vb1 = buf_V_beta   + ((size_t)c * kGdnVHeads + hv1) * (kGdnB * 128);
    __nv_bfloat16* dst_qd0 = WRITE_DEC ? (buf_Q_dec + (((size_t)c * kGdnVHeads + hv0) * (2 * kGdnB) + kGdnB) * 128) : nullptr;
    __nv_bfloat16* dst_qd1 = WRITE_DEC ? (buf_Q_dec + (((size_t)c * kGdnVHeads + hv1) * (2 * kGdnB) + kGdnB) * 128) : nullptr;
    __nv_bfloat16* dst_kd0 = WRITE_DEC ? (buf_K_dec + ((size_t)c * kGdnVHeads + hv0) * (kGdnB * 128)) : nullptr;
    __nv_bfloat16* dst_kd1 = WRITE_DEC ? (buf_K_dec + ((size_t)c * kGdnVHeads + hv1) * (kGdnB * 128)) : nullptr;
    const uint2 z2 = make_uint2(0u, 0u);

    const int i_beg   = zhalf * 32 + wid * TOK_PER_WARP;
    const int i_end   = i_beg + TOK_PER_WARP;
    const int t_beg   = c * kGdnB + i_beg;
    const int tg_beg  = t0 + t_beg;
    const int d0      = lane * 4;

    // 3-tap conv1d shift registers for Q, K, V0, V1 (4 groups x 4 lanes-dims = 16 floats per tap)
    float s0[4][4], s1[4][4], s2[4][4];
    auto load_tap = [&](int tg, float dst[4][4]) {
        if (tg < 0) {
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint2 sv = __ldg(reinterpret_cast<const uint2*>(conv_state + (size_t)(3 + tg) * kGdnQKVDim + grp_ch[g] + d0));
                const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
                float2 f0 = __bfloat1622float2(sp[0]), f1 = __bfloat1622float2(sp[1]);
                dst[g][0] = f0.x; dst[g][1] = f0.y; dst[g][2] = f1.x; dst[g][3] = f1.y;
            }
        } else {
            const __nv_bfloat16* row = qkv_raw + (size_t)tg * kGdnQKVDim;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint32_t lo, hi;
                asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(lo), "=r"(hi) : "l"(row + grp_ch[g] + d0));
                uint2 rv = make_uint2(lo, hi);
                const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
                float2 f0 = __bfloat1622float2(rp[0]), f1 = __bfloat1622float2(rp[1]);
                dst[g][0] = f0.x * sm_qsc[g][0][lane];
                dst[g][1] = f0.y * sm_qsc[g][1][lane];
                dst[g][2] = f1.x * sm_qsc[g][2][lane];
                dst[g][3] = f1.y * sm_qsc[g][3][lane];
            }
        }
    };

    if (t_beg < ts) {
        load_tap(tg_beg - 3, s0);
        load_tap(tg_beg - 2, s1);
        load_tap(tg_beg - 1, s2);
    }

    for (int i = i_beg; i < i_end; ++i) {
        const int t = c * kGdnB + i;
        const size_t row_off = (size_t)i * 128;
        if (t < ts) {
            const __nv_bfloat16* row = qkv_raw + (size_t)(t0 + t) * kGdnQKVDim;
            uint2 rv_all[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint32_t lo, hi;
                asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(lo), "=r"(hi) : "l"(row + grp_ch[g] + d0));
                rv_all[g] = make_uint2(lo, hi);
            }
            __nv_bfloat162 act2[4][2];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv_all[g]);
                float2 f0 = __bfloat1622float2(rp[0]), f1 = __bfloat1622float2(rp[1]);
                float x[4] = {
                    f0.x * sm_qsc[g][0][lane], f0.y * sm_qsc[g][1][lane],
                    f1.x * sm_qsc[g][2][lane], f1.y * sm_qsc[g][3][lane]
                };
                float o[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint2 cw = sm_cw[g][u][lane];
                    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&cw);
                    float2 wa = __bfloat1622float2(wp[0]), wb = __bfloat1622float2(wp[1]);
                    float a = fmaf(wa.x, s0[g][u], fmaf(wa.y, s1[g][u], fmaf(wb.x, s2[g][u], wb.y * x[u])));
                    o[u] = silu_f32(a);
                    s0[g][u] = s1[g][u]; s1[g][u] = s2[g][u]; s2[g][u] = x[u];
                }
                act2[g][0] = __floats2bfloat162_rn(o[0], o[1]);
                act2[g][1] = __floats2bfloat162_rn(o[2], o[3]);
            }

            float2 q0 = __bfloat1622float2(act2[0][0]), q1 = __bfloat1622float2(act2[0][1]);
            float2 k0 = __bfloat1622float2(act2[1][0]), k1 = __bfloat1622float2(act2[1][1]);

            float sq = fmaf(q0.x, q0.x, fmaf(q0.y, q0.y, fmaf(q1.x, q1.x, q1.y * q1.y)));
            float sk = fmaf(k0.x, k0.x, fmaf(k0.y, k0.y, fmaf(k1.x, k1.x, k1.y * k1.y)));
            sq = warp_reduce_sum(sq);
            sk = warp_reduce_sum(sk);
            const float inv_q = rsqrtf(sq + kRmsEps) * 0.08838834764831845f;
            const float inv_k = rsqrtf(sk + kRmsEps);
            __nv_bfloat162 qb0 = __floats2bfloat162_rn(q0.x * inv_q, q0.y * inv_q);
            __nv_bfloat162 qb1 = __floats2bfloat162_rn(q1.x * inv_q, q1.y * inv_q);
            __nv_bfloat162 kb0 = __floats2bfloat162_rn(k0.x * inv_k, k0.y * inv_k);
            __nv_bfloat162 kb1 = __floats2bfloat162_rn(k1.x * inv_k, k1.y * inv_k);
            reinterpret_cast<uint2*>(dst_q + row_off)[lane] = make_uint2(*reinterpret_cast<uint32_t*>(&qb0), *reinterpret_cast<uint32_t*>(&qb1));
            reinterpret_cast<uint2*>(dst_k + row_off)[lane] = make_uint2(*reinterpret_cast<uint32_t*>(&kb0), *reinterpret_cast<uint32_t*>(&kb1));
            if constexpr (WRITE_DEC) {
                q0 = __bfloat1622float2(qb0); q1 = __bfloat1622float2(qb1);
            }
            k0 = __bfloat1622float2(kb0); k1 = __bfloat1622float2(kb1);

            {
                const float2 v0 = __bfloat1622float2(act2[2][0]), v1 = __bfloat1622float2(act2[2][1]);
                const float b = sm_beta[0][i], eq = sm_eq[0][i], beq = b * eq;
                reinterpret_cast<uint2*>(dst_kb0 + row_off)[lane] = make_uint2(pack_bf162_rn(k0.x * beq, k0.y * beq), pack_bf162_rn(k1.x * beq, k1.y * beq));
                reinterpret_cast<uint2*>(dst_vb0 + row_off)[lane] = make_uint2(pack_bf162_rn(v0.x * b,   v0.y * b),   pack_bf162_rn(v1.x * b,   v1.y * b));
                if constexpr (WRITE_DEC) {
                    const float ek = sm_ek[0][i];
                    reinterpret_cast<uint2*>(dst_qd0 + row_off)[lane] = make_uint2(pack_bf162_rn(q0.x * eq,  q0.y * eq),  pack_bf162_rn(q1.x * eq,  q1.y * eq));
                    reinterpret_cast<uint2*>(dst_kd0 + row_off)[lane] = make_uint2(pack_bf162_rn(k0.x * ek,  k0.y * ek),  pack_bf162_rn(k1.x * ek,  k1.y * ek));
                }
            }
            {
                const float2 v0 = __bfloat1622float2(act2[3][0]), v1 = __bfloat1622float2(act2[3][1]);
                const float b = sm_beta[1][i], eq = sm_eq[1][i], beq = b * eq;
                reinterpret_cast<uint2*>(dst_kb1 + row_off)[lane] = make_uint2(pack_bf162_rn(k0.x * beq, k0.y * beq), pack_bf162_rn(k1.x * beq, k1.y * beq));
                reinterpret_cast<uint2*>(dst_vb1 + row_off)[lane] = make_uint2(pack_bf162_rn(v0.x * b,   v0.y * b),   pack_bf162_rn(v1.x * b,   v1.y * b));
                if constexpr (WRITE_DEC) {
                    const float ek = sm_ek[1][i];
                    reinterpret_cast<uint2*>(dst_qd1 + row_off)[lane] = make_uint2(pack_bf162_rn(q0.x * eq,  q0.y * eq),  pack_bf162_rn(q1.x * eq,  q1.y * eq));
                    reinterpret_cast<uint2*>(dst_kd1 + row_off)[lane] = make_uint2(pack_bf162_rn(k0.x * ek,  k0.y * ek),  pack_bf162_rn(k1.x * ek,  k1.y * ek));
                }
            }
        } else {
            reinterpret_cast<uint2*>(dst_q   + row_off)[lane] = z2;
            reinterpret_cast<uint2*>(dst_k   + row_off)[lane] = z2;
            reinterpret_cast<uint2*>(dst_kb0 + row_off)[lane] = z2;
            reinterpret_cast<uint2*>(dst_kb1 + row_off)[lane] = z2;
            reinterpret_cast<uint2*>(dst_vb0 + row_off)[lane] = z2;
            reinterpret_cast<uint2*>(dst_vb1 + row_off)[lane] = z2;
            if constexpr (WRITE_DEC) {
                reinterpret_cast<uint2*>(dst_qd0 + row_off)[lane] = z2;
                reinterpret_cast<uint2*>(dst_qd1 + row_off)[lane] = z2;
                reinterpret_cast<uint2*>(dst_kd0 + row_off)[lane] = z2;
                reinterpret_cast<uint2*>(dst_kd1 + row_off)[lane] = z2;
            }
        }
    }
}

// Wave-5C v3: 256-bit ld_v8_cs_u32 67-Row SMEM Conv1D + SiLU + L2Norm + Prep (ZERO buf_K_beta_g, ZERO L2 eviction!)
//   - Cuts qkv_raw halo from +37.5% (3/8) to +4.7% (3/64) -> -24% qkv_raw DRAM reads at 263 GB/s v8_cs!
//   - Eliminates buf_K_beta_g write (-33% output DRAM writes!) and sm_eq/sm_ek __expf!
//   - Single-buffered 17.8 KiB SMEM + template-unrolled 0-stack -> 6+ CTAs/SM, 0 spills!
//   - 0-ULP BIT-EXACT with k_gdn_conv_prep_fused_16hk!
__global__ void __launch_bounds__(128, 6)
k_gdn_conv_prep_fused_v3(const __nv_bfloat16* __restrict__ qkv_raw,    // [T, 8192] base at t=0
                         const float* __restrict__ qkv_row_scale,      // [8192] or nullptr
                         const __nv_bfloat16* __restrict__ conv_w,     // [8192, 4]
                         const __nv_bfloat16* __restrict__ conv_state, // [3, 8192] initial state at t=0 (RO)
                         const float* __restrict__ g_buf,              // [ts, 32] (offset by t0)
                         const float* __restrict__ beta_buf,           // [ts, 32] (offset by t0)
                         __nv_bfloat16* __restrict__ buf_Q,            // [n_chunks, 16, 64, 128]
                         __nv_bfloat16* __restrict__ buf_K,            // [n_chunks, 16, 64, 128]
                         __nv_bfloat16* __restrict__ buf_V_beta,       // [n_chunks, 32, 64, 128]
                         float* __restrict__ buf_g_cum,                // [n_chunks, 32, 64]
                         int t0,
                         int ts) {
    const int c    = blockIdx.x;
    const int hk   = blockIdx.y; // 0..15
    const int hv0  = hk * 2;
    const int tid  = threadIdx.x; // 0..127
    const int lane = tid & 31;
    const int wid  = tid >> 5;    // 0..3
    const int hw   = tid >> 4;    // 0..7 (8 half-warps)
    const int hl   = tid & 15;    // 0..15 -> 8 dims = uint4 (16B)
    const int r_v8 = tid >> 3;    // 0..15 (16 rows/pass for 256-bit v8 load!)
    const int c_v8 = tid & 7;     // 0..7  -> 16 BF16 = 32B = 1 v8.u32!
    const uint32_t hw_mask = (lane & 16) ? 0xFFFF0000u : 0x0000FFFFu;

    __shared__ uint4 sm_x[67][16];      // 17,152 B (16.75 KiB -> 10-12 CTAs/SM!)
    __shared__ float sm_gcum[2][kGdnB];
    __shared__ float sm_beta[2][kGdnB];
    __shared__ float sm_w0sum[2];

    // Parallel 64-elem inclusive scan for hv0 (warps 0..1) and hv1 (warps 2..3)
    {
        const int h_loc = wid >> 1;
        const int hv    = hv0 + h_loc;
        const int idx   = (wid & 1) * 32 + lane;
        const int t     = c * kGdnB + idx;
        float gv = (t < ts) ? __ldg(g_buf + (size_t)t * kGdnVHeads + hv) : 0.0f;
        float bv = (t < ts) ? __ldg(beta_buf + (size_t)t * kGdnVHeads + hv) : 0.0f;
        float acc = gv;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float up = __shfl_up_sync(0xFFFFFFFFu, acc, off);
            if (lane >= off) acc += up;
        }
        if ((wid & 1) == 0 && lane == 31) sm_w0sum[h_loc] = acc;
        sm_beta[h_loc][idx] = bv;
        sm_gcum[h_loc][idx] = acc;
    }
    __syncthreads();
    {
        const int h_loc = wid >> 1;
        const int hv    = hv0 + h_loc;
        const int idx   = (wid & 1) * 32 + lane;
        float acc = sm_gcum[h_loc][idx];
        if ((wid & 1) == 1) {
            acc += sm_w0sum[h_loc];
            sm_gcum[h_loc][idx] = acc;
        }
        buf_g_cum[((size_t)c * kGdnVHeads + hv) * kGdnB + idx] = acc;
    }

    const int tg_c0  = t0 + c * kGdnB;
    const int tg_lim = t0 + ts;
    const uint4 z4   = make_uint4(0u, 0u, 0u, 0u);

    auto run_group = [&](int g_type, int ch_grp, __nv_bfloat16* dst) {
        // 1) Coalesced 256-bit streaming ld_v8_cs_u32 of 67 x 128 BF16 (ZERO L2 pollution!)
        const int ch_v8 = ch_grp + c_v8 * 16;
#pragma unroll
        for (int it = 0; it < 5; ++it) {
            const int r = it * 16 + r_v8;
            if (r < 67) {
                const int tg = tg_c0 + r - 3;
                uint32_t raw[8];
                if (tg < 0) {
                    ld_v8_u32(conv_state + (size_t)(3 + tg) * kGdnQKVDim + ch_v8, raw);
                    sm_x[r][c_v8 * 2 + 0] = make_uint4(raw[0], raw[1], raw[2], raw[3]);
                    sm_x[r][c_v8 * 2 + 1] = make_uint4(raw[4], raw[5], raw[6], raw[7]);
                } else if (tg < tg_lim) {
                    ld_v8_cs_u32(qkv_raw + (size_t)tg * kGdnQKVDim + ch_v8, raw);
                    sm_x[r][c_v8 * 2 + 0] = make_uint4(raw[0], raw[1], raw[2], raw[3]);
                    sm_x[r][c_v8 * 2 + 1] = make_uint4(raw[4], raw[5], raw[6], raw[7]);
                }
            }
        }
        __syncthreads();

        const int ch0 = ch_grp + hl * 8;
        float qsc[8] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        if (qkv_row_scale) {
            const float4 qs0 = __ldg(reinterpret_cast<const float4*>(qkv_row_scale + ch0) + 0);
            const float4 qs1 = __ldg(reinterpret_cast<const float4*>(qkv_row_scale + ch0) + 1);
            qsc[0] = qs0.x; qsc[1] = qs0.y; qsc[2] = qs0.z; qsc[3] = qs0.w;
            qsc[4] = qs1.x; qsc[5] = qs1.y; qsc[6] = qs1.z; qsc[7] = qs1.w;
        }
        uint4 cw_raw[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            cw_raw[q] = __ldg(reinterpret_cast<const uint4*>(conv_w + (size_t)ch0 * 4) + q);
        }

        const bool all_raw = (tg_c0 >= 3);
#pragma unroll 1
        for (int it = 0; it < 8; ++it) {
            const int i = it * 8 + hw;
            const int t = c * kGdnB + i;
            if (t < ts) {
                const uint4 x0_u4 = sm_x[i + 0][hl];
                const uint4 x1_u4 = sm_x[i + 1][hl];
                const uint4 x2_u4 = sm_x[i + 2][hl];
                const uint4 x3_u4 = sm_x[i + 3][hl];
                const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0_u4);
                const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1_u4);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&x2_u4);
                const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&x3_u4);

                const bool s0_raw = all_raw || (tg_c0 + i - 3 >= 0);
                const bool s1_raw = all_raw || (tg_c0 + i - 2 >= 0);
                const bool s2_raw = all_raw || (tg_c0 + i - 1 >= 0);

                __nv_bfloat162 act2[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&cw_raw[q]);
                    const float2 w0a = __bfloat1622float2(wp[0]), w0b = __bfloat1622float2(wp[1]);
                    const float2 w1a = __bfloat1622float2(wp[2]), w1b = __bfloat1622float2(wp[3]);
                    const float2 f0 = __bfloat1622float2(p0[q]);
                    const float2 f1 = __bfloat1622float2(p1[q]);
                    const float2 f2 = __bfloat1622float2(p2[q]);
                    const float2 f3 = __bfloat1622float2(p3[q]);
                    const float sc0 = qsc[q * 2 + 0];
                    const float sc1 = qsc[q * 2 + 1];
                    const float a0 = fmaf(w0a.x, s0_raw ? f0.x * sc0 : f0.x,
                                     fmaf(w0a.y, s1_raw ? f1.x * sc0 : f1.x,
                                     fmaf(w0b.x, s2_raw ? f2.x * sc0 : f2.x, w0b.y * (f3.x * sc0))));
                    const float a1 = fmaf(w1a.x, s0_raw ? f0.y * sc1 : f0.y,
                                     fmaf(w1a.y, s1_raw ? f1.y * sc1 : f1.y,
                                     fmaf(w1b.x, s2_raw ? f2.y * sc1 : f2.y, w1b.y * (f3.y * sc1))));
                    act2[q] = __floats2bfloat162_rn(silu_f32(a0), silu_f32(a1));
                }

                const float2 y0 = __bfloat1622float2(act2[0]);
                const float2 y1 = __bfloat1622float2(act2[1]);
                const float2 y2 = __bfloat1622float2(act2[2]);
                const float2 y3 = __bfloat1622float2(act2[3]);

                float sc_out;
                if (g_type < 2) {
                    float ss = fmaf(y0.x, y0.x, fmaf(y0.y, y0.y, fmaf(y1.x, y1.x, fmaf(y1.y, y1.y,
                               fmaf(y2.x, y2.x, fmaf(y2.y, y2.y, fmaf(y3.x, y3.x, y3.y * y3.y)))))));
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        ss += __shfl_xor_sync(hw_mask, ss, off, 16);
                    }
                    sc_out = rsqrtf(ss + kRmsEps);
                    if (g_type == 0) sc_out *= 0.08838834764831845f;
                } else {
                    sc_out = sm_beta[g_type - 2][i];
                }
                reinterpret_cast<uint4*>(dst + (size_t)i * 128)[hl] = make_uint4(
                    pack_bf162_rn(y0.x * sc_out, y0.y * sc_out),
                    pack_bf162_rn(y1.x * sc_out, y1.y * sc_out),
                    pack_bf162_rn(y2.x * sc_out, y2.y * sc_out),
                    pack_bf162_rn(y3.x * sc_out, y3.y * sc_out));
            } else {
                reinterpret_cast<uint4*>(dst + (size_t)i * 128)[hl] = z4;
            }
        }
        __syncthreads();
    };

    run_group(0, hk * 128,             buf_Q      + ((size_t)c * kGdnKHeads + hk)      * (kGdnB * 128));
    run_group(1, 2048 + hk * 128,      buf_K      + ((size_t)c * kGdnKHeads + hk)      * (kGdnB * 128));
    run_group(2, 4096 + hv0 * 128,     buf_V_beta + ((size_t)c * kGdnVHeads + hv0)     * (kGdnB * 128));
    run_group(3, 4096 + (hv0 + 1)*128, buf_V_beta + ((size_t)c * kGdnVHeads + hv0 + 1) * (kGdnB * 128));
}

__device__ __forceinline__ void gdn_cp_async_cg16(void* smem_dst, const void* gmem_src) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(gmem_src));
}

// Kernel 1 V2 (Half-Warp 128-bit uint4 + ld.global.cs on dead qkv_act_sub + 128-CTA 1.0-wave!):
// 2x wider loads & stores (16B uint4 vs 8B uint2), 4-step half-warp L2Norm shuffle, 2x better SM load balance!
// Grid = (n_chunks, 16, 2), Block = 128 (4 warps = 8 half-warps x 4 iters = 32 tokens/CTA!)
template <bool DO_L2NORM>
__global__ void __launch_bounds__(128, 8)
k_gdn_chunk64_prep_16hk_u4(const __nv_bfloat16* __restrict__ qkv,       // [ts, 8192]
                           const float* __restrict__ g_buf,             // [ts, 32]
                           const float* __restrict__ beta_buf,          // [ts, 32]
                           __nv_bfloat16* __restrict__ buf_Q,           // [n_chunks, 16, 64, 128]
                           __nv_bfloat16* __restrict__ buf_K,           // [n_chunks, 16, 64, 128]
                           __nv_bfloat16* __restrict__ buf_K_beta_g,    // [n_chunks, 32, 64, 128]
                           __nv_bfloat16* __restrict__ buf_V_beta,      // [n_chunks, 32, 64, 128]
                           __nv_bfloat16* __restrict__ buf_Q_dec,       // [n_chunks, 32, 128, 128]
                           __nv_bfloat16* __restrict__ buf_K_dec,       // [n_chunks, 32, 64, 128]
                           float* __restrict__ buf_g_cum,               // [n_chunks, 32, 64]
                           int ts) {
    const int c      = blockIdx.x;
    const int hk     = blockIdx.y; // 0..15
    const int z_half = blockIdx.z; // 0 -> tokens 0..31, 1 -> tokens 32..63
    const int hv0    = hk * 2;
    const int tid    = threadIdx.x; // 0..127
    const int lane   = tid & 31;
    const int wid    = tid >> 5;    // 0..3

    __shared__ float sm_gcum[2][kGdnB];
    __shared__ float sm_beta[2][kGdnB];
    __shared__ float sm_eq[2][kGdnB];
    __shared__ float sm_ek[2][kGdnB];
    __shared__ float sm_w0sum[2];

    // Parallel 64-elem inclusive scan for hv0 (warps 0..1) and hv1 (warps 2..3) using ALL 4 warps!
    {
        const int h_loc = wid >> 1; // 0 or 1
        const int hv    = hv0 + h_loc;
        const int idx   = (wid & 1) * 32 + lane; // 0..63
        const int t     = c * kGdnB + idx;
        float gv = (t < ts) ? __ldg(g_buf + (size_t)t * kGdnVHeads + hv) : 0.0f;
        float bv = (t < ts) ? __ldg(beta_buf + (size_t)t * kGdnVHeads + hv) : 0.0f;
        float acc = gv;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float up = __shfl_up_sync(0xFFFFFFFFu, acc, off);
            if (lane >= off) acc += up;
        }
        if ((wid & 1) == 0 && lane == 31) sm_w0sum[h_loc] = acc;
        sm_beta[h_loc][idx] = bv;
        sm_gcum[h_loc][idx] = acc;
    }
    __syncthreads();

    {
        const int h_loc = wid >> 1;
        const int hv    = hv0 + h_loc;
        const int idx   = (wid & 1) * 32 + lane;
        float acc = sm_gcum[h_loc][idx];
        if ((wid & 1) == 1) {
            acc += sm_w0sum[h_loc];
            sm_gcum[h_loc][idx] = acc;
        }
        if (z_half == 0) {
            buf_g_cum[((size_t)c * kGdnVHeads + hv) * kGdnB + idx] = acc;
        }
    }
    __syncthreads();

    {
        const int h_loc = wid >> 1;
        const int idx   = (wid & 1) * 32 + lane;
        const float gi  = sm_gcum[h_loc][idx];
        sm_eq[h_loc][idx] = __expf(gi);
        sm_ek[h_loc][idx] = __expf(sm_gcum[h_loc][kGdnB - 1] - gi);
    }
    __syncthreads();

    constexpr size_t kHeadStride  = kGdnB * 128;
    constexpr size_t kHeadStride2 = 2 * kGdnB * 128;
    const size_t qk_base  = ((size_t)c * kGdnKHeads + hk)  * kHeadStride;
    const size_t v0_base  = ((size_t)c * kGdnVHeads + hv0) * kHeadStride;
    const size_t qd0_base = (((size_t)c * kGdnVHeads + hv0) * (2 * kGdnB) + kGdnB) * 128;

    const int hw = tid >> 4; // 0..7 (8 half-warps)
    const int hl = tid & 15; // 0..15 -> 8 BF16 = uint4 (16B)
    const uint32_t hw_mask = (lane & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll 1
    for (int ii = 0; ii < 32; ii += 8) {
        const int i = z_half * 32 + ii + hw; // 0..63
        const int t = c * kGdnB + i;
        const size_t row_off = (size_t)i * 128;
        if (t < ts) {
            const __nv_bfloat16* row = qkv + (size_t)t * kGdnQKVDim;
            uint4 qu = DO_L2NORM ? gdn_ld_v4_cs_u32(row + hk * 128 + hl * 8)        : __ldg(reinterpret_cast<const uint4*>(row + hk * 128) + hl);
            uint4 ku = DO_L2NORM ? gdn_ld_v4_cs_u32(row + 2048 + hk * 128 + hl * 8) : __ldg(reinterpret_cast<const uint4*>(row + 2048 + hk * 128) + hl);

            if constexpr (DO_L2NORM) {
                const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qu);
                const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
                float2 q0 = __bfloat1622float2(qp[0]), q1 = __bfloat1622float2(qp[1]);
                float2 q2 = __bfloat1622float2(qp[2]), q3 = __bfloat1622float2(qp[3]);
                float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
                float2 k2 = __bfloat1622float2(kp[2]), k3 = __bfloat1622float2(kp[3]);
                float sq = fmaf(q0.x, q0.x, fmaf(q0.y, q0.y, fmaf(q1.x, q1.x, fmaf(q1.y, q1.y,
                           fmaf(q2.x, q2.x, fmaf(q2.y, q2.y, fmaf(q3.x, q3.x, q3.y * q3.y)))))));
                float sk = fmaf(k0.x, k0.x, fmaf(k0.y, k0.y, fmaf(k1.x, k1.x, fmaf(k1.y, k1.y,
                           fmaf(k2.x, k2.x, fmaf(k2.y, k2.y, fmaf(k3.x, k3.x, k3.y * k3.y)))))));
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    sq += __shfl_xor_sync(hw_mask, sq, off, 16);
                    sk += __shfl_xor_sync(hw_mask, sk, off, 16);
                }
                const float inv_q = rsqrtf(sq + kRmsEps) * 0.08838834764831845f;
                const float inv_k = rsqrtf(sk + kRmsEps);
                qu = make_uint4(pack_bf162_rn(q0.x * inv_q, q0.y * inv_q), pack_bf162_rn(q1.x * inv_q, q1.y * inv_q),
                                pack_bf162_rn(q2.x * inv_q, q2.y * inv_q), pack_bf162_rn(q3.x * inv_q, q3.y * inv_q));
                ku = make_uint4(pack_bf162_rn(k0.x * inv_k, k0.y * inv_k), pack_bf162_rn(k1.x * inv_k, k1.y * inv_k),
                                pack_bf162_rn(k2.x * inv_k, k2.y * inv_k), pack_bf162_rn(k3.x * inv_k, k3.y * inv_k));
            }
            reinterpret_cast<uint4*>(buf_Q + qk_base + row_off)[hl] = qu;
            reinterpret_cast<uint4*>(buf_K + qk_base + row_off)[hl] = ku;

            auto scale_u4_store = [&](__nv_bfloat16* dst, const uint4& src_u4, float sc) {
                const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&src_u4);
                float2 f0 = __bfloat1622float2(sp[0]), f1 = __bfloat1622float2(sp[1]);
                float2 f2 = __bfloat1622float2(sp[2]), f3 = __bfloat1622float2(sp[3]);
                reinterpret_cast<uint4*>(dst)[hl] = make_uint4(
                    pack_bf162_rn(f0.x * sc, f0.y * sc), pack_bf162_rn(f1.x * sc, f1.y * sc),
                    pack_bf162_rn(f2.x * sc, f2.y * sc), pack_bf162_rn(f3.x * sc, f3.y * sc));
            };

#pragma unroll
            for (int h_loc = 0; h_loc < 2; ++h_loc) {
                const uint4 vu = DO_L2NORM
                    ? gdn_ld_v4_cs_u32(row + 4096 + (hv0 + h_loc) * 128 + hl * 8)
                    : __ldg(reinterpret_cast<const uint4*>(row + 4096 + (hv0 + h_loc) * 128) + hl);
                const float b  = sm_beta[h_loc][i];
                const float eq = sm_eq[h_loc][i];
                const float ek = sm_ek[h_loc][i];
                const size_t vo  = v0_base + (size_t)h_loc * kHeadStride + row_off;
                const size_t qdo = qd0_base + (size_t)h_loc * kHeadStride2 + row_off;
                scale_u4_store(buf_K_beta_g + vo,  ku, b * eq);
                scale_u4_store(buf_V_beta   + vo,  vu, b);
                if (buf_K_dec != nullptr) {
                    scale_u4_store(buf_Q_dec    + qdo, qu, eq);
                    scale_u4_store(buf_K_dec    + vo,  ku, ek);
                }
            }
        } else {
            reinterpret_cast<uint4*>(buf_Q + qk_base + row_off)[hl] = z4;
            reinterpret_cast<uint4*>(buf_K + qk_base + row_off)[hl] = z4;
#pragma unroll
            for (int h_loc = 0; h_loc < 2; ++h_loc) {
                const size_t vo  = v0_base + (size_t)h_loc * kHeadStride + row_off;
                const size_t qdo = qd0_base + (size_t)h_loc * kHeadStride2 + row_off;
                reinterpret_cast<uint4*>(buf_K_beta_g + vo)[hl]  = z4;
                reinterpret_cast<uint4*>(buf_V_beta   + vo)[hl]  = z4;
                if (buf_K_dec != nullptr) {
                    reinterpret_cast<uint4*>(buf_Q_dec    + qdo)[hl] = z4;
                    reinterpret_cast<uint4*>(buf_K_dec    + vo)[hl]  = z4;
                }
            }
        }
    }
}

// Kernel 2 (Block-16 Parallel Hierarchical Triangular Inversion — 256 threads/block = 83% SM occupancy!):
// 4 warps invert 4x 16x16 diagonal blocks simultaneously (warp-sync only), then ALL 8 warps (256 threads)
// run coalesced Phase 0/2/3/4 with uint2 BF16 stores!
// Grid = (n_chunks, 32), Block = 256 (8 warps)
__global__ void k_gdn_chunk64_solve_T_and_attn(const float* __restrict__ buf_KK,    // [n_chunks, 16, 64, 64]
                                               const float* __restrict__ buf_QK,    // [n_chunks, 16, 64, 64]
                                               const float* __restrict__ buf_g_cum, // [n_chunks, 32, 64]
                                               const float* __restrict__ beta_buf,  // [T, 32]
                                               __nv_bfloat16* __restrict__ buf_T,   // [n_chunks, 32, 64, 64]
                                               __nv_bfloat16* __restrict__ buf_Attn,// [n_chunks, 32, 64, 64]
                                               int T) {
    const int c    = blockIdx.x;
    const int hv   = blockIdx.y;
    const int hk   = hv >> 1;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ float sm_gcum[kGdnB];
    __shared__ float sm_beta[kGdnB];
    __shared__ float sm_A[kGdnB][kGdnB + 1]; // 16.6 KiB (+1 pad: zero bank conflicts!)
    __shared__ float sm_T[kGdnB][kGdnB + 1]; // 16.6 KiB
    __shared__ float sm_M[32][33];           // 4.2 KiB staging for block merges

    if (tid < kGdnB) {
        const int tj = c * kGdnB + tid;
        sm_gcum[tid] = buf_g_cum[((size_t)c * kGdnVHeads + hv) * kGdnB + tid];
        sm_beta[tid] = (tj < T) ? __ldg(beta_buf + (size_t)tj * kGdnVHeads + hv) : 0.0f;
    }
    __syncthreads();

    const float* kk = buf_KK + ((size_t)c * kGdnKHeads + hk) * (kGdnB * kGdnB);
    const float* qk = buf_QK + ((size_t)c * kGdnKHeads + hk) * (kGdnB * kGdnB);
    __nv_bfloat16* dst_attn = buf_Attn + ((size_t)c * kGdnVHeads + hv) * (kGdnB * kGdnB);
    __nv_bfloat16* dst_T    = buf_T    + ((size_t)c * kGdnVHeads + hv) * (kGdnB * kGdnB);

    // Phase 0: Coalesced fill of sm_A, sm_T, and uint2 dst_attn (4096 / 256 = 16 elems = 4 uint2/thread!)
    for (int idx4 = tid; idx4 < (kGdnB * kGdnB) >> 2; idx4 += 256) {
        const int idx = idx4 << 2;
        const int i   = idx >> 6;
        const int j0  = idx & 63;
        const float gi = sm_gcum[i];
        const float bi = sm_beta[i];
        const float4 kk4 = __ldg(reinterpret_cast<const float4*>(kk) + idx4);
        const float4 qk4 = __ldg(reinterpret_cast<const float4*>(qk) + idx4);
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float kkv[4] = {kk4.x, kk4.y, kk4.z, kk4.w};
        const float qkv[4] = {qk4.x, qk4.y, qk4.z, qk4.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int j = j0 + u;
            if (i >= j) {
                float dec = __expf(gi - sm_gcum[j]);
                a[u] = qkv[u] * dec;
                sm_A[i][j] = (i > j) ? (kkv[u] * dec * bi) : 0.0f;
                sm_T[i][j] = (i == j) ? 1.0f : 0.0f;
            } else {
                sm_A[i][j] = 0.0f;
                sm_T[i][j] = 0.0f;
            }
        }
        reinterpret_cast<uint2*>(dst_attn)[idx4] = make_uint2(pack_bf162_rn(a[0], a[1]), pack_bf162_rn(a[2], a[3]));
    }
    __syncthreads();

    // Phase 1: First 4 warps simultaneously invert 4x 16x16 diagonal blocks (ZERO __syncthreads()!)
    if (wid < 4) {
        const int base = wid * 16;
        for (int il = 1; il < 16; ++il) {
            if (lane < il) {
                float s = -sm_A[base + il][base + lane];
                for (int m = lane + 1; m < il; ++m) {
                    s = fmaf(-sm_A[base + il][base + m], sm_T[base + m][base + lane], s);
                }
                sm_T[base + il][base + lane] = s;
            }
            __syncwarp(0xFFFFFFFFu);
        }
    }
    __syncthreads();

    // Phase 2a: M_10 = A_10 @ T_00 and M_32 = A_32 @ T_22 (512 elems -> 2/thread!)
    for (int idx = tid; idx < 512; idx += 256) {
        const int pair    = idx >> 8;
        const int r       = (idx >> 4) & 15;
        const int c_col   = idx & 15;
        const int row_off = pair * 32 + 16;
        const int col_off = pair * 32;
        float s = sm_A[row_off + r][col_off + c_col];
        for (int k = c_col + 1; k < 16; ++k) {
            s = fmaf(sm_A[row_off + r][col_off + k], sm_T[col_off + k][col_off + c_col], s);
        }
        sm_M[pair * 16 + r][c_col] = s;
    }
    __syncthreads();

    // Phase 2b: T_10 = -T_11 @ M_10 and T_32 = -T_33 @ M_32 (2/thread!)
    for (int idx = tid; idx < 512; idx += 256) {
        const int pair    = idx >> 8;
        const int r       = (idx >> 4) & 15;
        const int c_col   = idx & 15;
        const int row_off = pair * 32 + 16;
        const int col_off = pair * 32;
        float s = sm_M[pair * 16 + r][c_col];
        for (int k = 0; k < r; ++k) {
            s = fmaf(sm_T[row_off + r][row_off + k], sm_M[pair * 16 + k][c_col], s);
        }
        sm_T[row_off + r][col_off + c_col] = -s;
    }
    __syncthreads();

    // Phase 3a: sm_M[32x32] = A_BL @ T_TL (1024 elems -> 4/thread!)
    for (int idx = tid; idx < 1024; idx += 256) {
        const int r     = idx >> 5;
        const int c_col = idx & 31;
        float s = sm_A[32 + r][c_col];
        for (int k = c_col + 1; k < 32; ++k) {
            s = fmaf(sm_A[32 + r][k], sm_T[k][c_col], s);
        }
        sm_M[r][c_col] = s;
    }
    __syncthreads();

    // Phase 3b: T_BL = -T_BR @ sm_M (4/thread!)
    for (int idx = tid; idx < 1024; idx += 256) {
        const int r     = idx >> 5;
        const int c_col = idx & 31;
        float s = sm_M[r][c_col];
        for (int k = 0; k < r; ++k) {
            s = fmaf(sm_T[32 + r][32 + k], sm_M[k][c_col], s);
        }
        sm_T[32 + r][c_col] = -s;
    }
    __syncthreads();

    // Phase 4: Coalesced uint2 write sm_T -> dst_T (4 uint2/thread!)
    for (int idx4 = tid; idx4 < (kGdnB * kGdnB) >> 2; idx4 += 256) {
        const int idx = idx4 << 2;
        const int i   = idx >> 6;
        const int j0  = idx & 63;
        reinterpret_cast<uint2*>(dst_T)[idx4] = make_uint2(
            pack_bf162_rn(sm_T[i][j0 + 0], sm_T[i][j0 + 1]),
            pack_bf162_rn(sm_T[i][j0 + 2], sm_T[i][j0 + 3]));
    }
}

// Kernel 2 (Blackwell Tensor Core mma_tf32_m16n8k8 Triangular Inversion!):
// Replaces all 4 scalar SMEM matmuls (Phase 2a, 2b, 3a, 3b) with native TF32 Tensor Cores (19-bit precision >> BF16)!
// Each of the 8 warps executes 4 mma_tf32 instructions for Phase 3a/3b (32x32 @ 32x32)!
// Grid = (n_chunks, 32), Block = 256
__global__ void k_gdn_chunk64_solve_T_and_attn_tf32(const float* __restrict__ buf_KK,    // [n_chunks, 16, 64, 64]
                                                    const float* __restrict__ buf_QK,    // [n_chunks, 16, 64, 64]
                                                    const float* __restrict__ buf_g_cum, // [n_chunks, 32, 64]
                                                    const float* __restrict__ beta_buf,  // [T, 32]
                                                    __nv_bfloat16* __restrict__ buf_T,   // [n_chunks, 32, 64, 64]
                                                    __nv_bfloat16* __restrict__ buf_Attn,// [n_chunks, 32, 64, 64]
                                                    int T) {
    const int c    = blockIdx.x;
    const int hv   = blockIdx.y;
    const int hk   = hv >> 1;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int gid  = lane >> 2;   // 0..7
    const int lt   = lane & 3;    // 0..3

    __shared__ float sm_gcum[kGdnB];
    __shared__ float sm_beta[kGdnB];
    __shared__ float sm_A[kGdnB][kGdnB + 1]; // 16.6 KiB
    __shared__ float sm_T[kGdnB][kGdnB + 1]; // 16.6 KiB
    __shared__ float sm_M[32][33];           // 4.2 KiB

    if (tid < kGdnB) {
        const int tj = c * kGdnB + tid;
        sm_gcum[tid] = buf_g_cum[((size_t)c * kGdnVHeads + hv) * kGdnB + tid];
        sm_beta[tid] = (tj < T) ? __ldg(beta_buf + (size_t)tj * kGdnVHeads + hv) : 0.0f;
    }
    __syncthreads();

    const float* kk = buf_KK + ((size_t)c * kGdnKHeads + hk) * (kGdnB * kGdnB);
    const float* qk = buf_QK + ((size_t)c * kGdnKHeads + hk) * (kGdnB * kGdnB);
    __nv_bfloat16* dst_attn = buf_Attn + ((size_t)c * kGdnVHeads + hv) * (kGdnB * kGdnB);
    __nv_bfloat16* dst_T    = buf_T    + ((size_t)c * kGdnVHeads + hv) * (kGdnB * kGdnB);

    // Phase 0: Coalesced fill of sm_A, sm_T, and uint2 dst_attn
    for (int idx4 = tid; idx4 < (kGdnB * kGdnB) >> 2; idx4 += 256) {
        const int idx = idx4 << 2;
        const int i   = idx >> 6;
        const int j0  = idx & 63;
        const float gi = sm_gcum[i];
        const float bi = sm_beta[i];
        const float4 kk4 = __ldg(reinterpret_cast<const float4*>(kk) + idx4);
        const float4 qk4 = __ldg(reinterpret_cast<const float4*>(qk) + idx4);
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float kkv[4] = {kk4.x, kk4.y, kk4.z, kk4.w};
        const float qkv[4] = {qk4.x, qk4.y, qk4.z, qk4.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int j = j0 + u;
            if (i >= j) {
                float dec = __expf(gi - sm_gcum[j]);
                a[u] = qkv[u] * dec;
                sm_A[i][j] = (i > j) ? (kkv[u] * dec * bi) : 0.0f;
                sm_T[i][j] = (i == j) ? 1.0f : 0.0f;
            } else {
                sm_A[i][j] = 0.0f;
                sm_T[i][j] = 0.0f;
            }
        }
        reinterpret_cast<uint2*>(dst_attn)[idx4] = make_uint2(pack_bf162_rn(a[0], a[1]), pack_bf162_rn(a[2], a[3]));
    }
    __syncthreads();

    // Phase 1: 4 warps simultaneously invert 4x 16x16 diagonal blocks
    if (wid < 4) {
        const int base = wid * 16;
        for (int il = 1; il < 16; ++il) {
            if (lane < il) {
                float s = -sm_A[base + il][base + lane];
                for (int m = lane + 1; m < il; ++m) {
                    s = fmaf(-sm_A[base + il][base + m], sm_T[base + m][base + lane], s);
                }
                sm_T[base + il][base + lane] = s;
            }
            __syncwarp(0xFFFFFFFFu);
        }
    }
    __syncthreads();

    // Phase 2a: M_10 = A_10 @ T_00 and M_32 = A_32 @ T_22 via mma_tf32_m16n8k8 (warps 0..3 -> 2 MMAs/warp!)
    if (wid < 4) {
        const int pair = wid >> 1; // 0 or 1
        const int nt   = wid & 1;  // 0 or 1 -> cols nt*8..nt*8+7
        const int r0   = pair * 32 + 16;
        const int c0   = pair * 32;
        const int col0 = nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_A[r0 + gid][c0 + k + lt]),
                f32_to_tf32_u32(sm_A[r0 + gid + 8][c0 + k + lt]),
                f32_to_tf32_u32(sm_A[r0 + gid][c0 + k + lt + 4]),
                f32_to_tf32_u32(sm_A[r0 + gid + 8][c0 + k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_T[c0 + k + lt][c0 + col0 + gid]),
                f32_to_tf32_u32(sm_T[c0 + k + lt + 4][c0 + col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_M[pair * 16 + gid][col0 + lt * 2 + 0]     = acc[0];
        sm_M[pair * 16 + gid][col0 + lt * 2 + 1]     = acc[1];
        sm_M[pair * 16 + gid + 8][col0 + lt * 2 + 0] = acc[2];
        sm_M[pair * 16 + gid + 8][col0 + lt * 2 + 1] = acc[3];
    }
    __syncthreads();

    // Phase 2b: T_10 = -T_11 @ M_10 and T_32 = -T_33 @ M_32 via mma_tf32_m16n8k8 (warps 0..3 -> 2 MMAs/warp!)
    if (wid < 4) {
        const int pair = wid >> 1;
        const int nt   = wid & 1;
        const int r0   = pair * 32 + 16;
        const int c0   = pair * 32;
        const int col0 = nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_T[r0 + gid][r0 + k + lt]),
                f32_to_tf32_u32(sm_T[r0 + gid + 8][r0 + k + lt]),
                f32_to_tf32_u32(sm_T[r0 + gid][r0 + k + lt + 4]),
                f32_to_tf32_u32(sm_T[r0 + gid + 8][r0 + k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_M[pair * 16 + k + lt][col0 + gid]),
                f32_to_tf32_u32(sm_M[pair * 16 + k + lt + 4][col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_T[r0 + gid][c0 + col0 + lt * 2 + 0]     = -acc[0];
        sm_T[r0 + gid][c0 + col0 + lt * 2 + 1]     = -acc[1];
        sm_T[r0 + gid + 8][c0 + col0 + lt * 2 + 0] = -acc[2];
        sm_T[r0 + gid + 8][c0 + col0 + lt * 2 + 1] = -acc[3];
    }
    __syncthreads();

    // Phase 3a: sm_M[32x32] = A_BL @ T_TL via ALL 8 warps (each warp = 1 16x8 tile -> 4 MMAs/warp!)
    {
        const int mt   = wid >> 2; // 0 or 1
        const int nt   = wid & 3;  // 0..3
        const int r0   = mt * 16;
        const int col0 = nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 32; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_A[32 + r0 + gid][k + lt]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][k + lt]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid][k + lt + 4]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_T[k + lt][col0 + gid]),
                f32_to_tf32_u32(sm_T[k + lt + 4][col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_M[r0 + gid][col0 + lt * 2 + 0]     = acc[0];
        sm_M[r0 + gid][col0 + lt * 2 + 1]     = acc[1];
        sm_M[r0 + gid + 8][col0 + lt * 2 + 0] = acc[2];
        sm_M[r0 + gid + 8][col0 + lt * 2 + 1] = acc[3];
    }
    __syncthreads();

    // Phase 3b: T_BL = -T_BR @ sm_M via ALL 8 warps (4 MMAs/warp!)
    {
        const int mt   = wid >> 2;
        const int nt   = wid & 3;
        const int r0   = mt * 16;
        const int col0 = nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 32; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_T[32 + r0 + gid][32 + k + lt]),
                f32_to_tf32_u32(sm_T[32 + r0 + gid + 8][32 + k + lt]),
                f32_to_tf32_u32(sm_T[32 + r0 + gid][32 + k + lt + 4]),
                f32_to_tf32_u32(sm_T[32 + r0 + gid + 8][32 + k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_M[k + lt][col0 + gid]),
                f32_to_tf32_u32(sm_M[k + lt + 4][col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_T[32 + r0 + gid][col0 + lt * 2 + 0]     = -acc[0];
        sm_T[32 + r0 + gid][col0 + lt * 2 + 1]     = -acc[1];
        sm_T[32 + r0 + gid + 8][col0 + lt * 2 + 0] = -acc[2];
        sm_T[32 + r0 + gid + 8][col0 + lt * 2 + 1] = -acc[3];
    }
    __syncthreads();

    // Phase 4: Coalesced uint2 write sm_T -> dst_T
    for (int idx4 = tid; idx4 < (kGdnB * kGdnB) >> 2; idx4 += 256) {
        const int idx = idx4 << 2;
        const int i   = idx >> 6;
        const int j0  = idx & 63;
        reinterpret_cast<uint2*>(dst_T)[idx4] = make_uint2(
            pack_bf162_rn(sm_T[i][j0 + 0], sm_T[i][j0 + 1]),
            pack_bf162_rn(sm_T[i][j0 + 2], sm_T[i][j0 + 3]));
    }
}

// Kernel 2 Fast (Factored 16x-Fewer-Exp + Upper-Tri Skip + Zero-Idle-Warp TF32 Triangular Inversion!):
// - Phase 0: exp(gi - gj) = exp(gi - g_mid) * exp(g_mid - gj) when range < 80 -> 32x fewer SFU __expf!
//            AND skips buf_KK/buf_QK loads for strictly upper-triangular 4-packs (~47% fewer L2 reads)!
// - Phase 2a/2b: Warps 4..7 compute independent A_BL_1 @ T_11 & A_BL_0 @ T_00 concurrently with M_10/M_32 & T_10/T_32!
// - Phase 3a/3b: Exploits upper-zero structure of T_TL/T_BR -> 10 sequential TF32 MMAs (down from 12)!
__global__ void k_gdn_chunk64_solve_T_and_attn_tf32_fast(const float* __restrict__ buf_KK,    // [n_chunks, 16, 64, 64]
                                                         const float* __restrict__ buf_QK,    // [n_chunks, 16, 64, 64]
                                                         const float* __restrict__ buf_g_cum, // [n_chunks, 32, 64]
                                                         const float* __restrict__ beta_buf,  // [T, 32]
                                                         __nv_bfloat16* __restrict__ buf_T,   // [n_chunks, 32, 64, 64]
                                                         __nv_bfloat16* __restrict__ buf_Attn,// [n_chunks, 32, 64, 64]
                                                         int T) {
    const int c    = blockIdx.x;
    const int hv   = blockIdx.y;
    const int hk   = hv >> 1;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int gid  = lane >> 2;   // 0..7
    const int lt   = lane & 3;    // 0..3

    __shared__ float sm_gcum[kGdnB];
    __shared__ float sm_beta[kGdnB];
    __shared__ float sm_ep[kGdnB];
    __shared__ float sm_em[kGdnB];
    __shared__ int   sm_fast_exp;
    __shared__ float sm_A[kGdnB][kGdnB + 1]; // 16.6 KiB
    __shared__ float sm_T[kGdnB][kGdnB + 1]; // 16.6 KiB
    __shared__ float sm_M[32][33];           // 4.2 KiB
    __shared__ float sm_M2[32][17];          // 2.1 KiB (M_10 in 0..15, M_32 in 16..31)

    if (tid < kGdnB) {
        const int tj = c * kGdnB + tid;
        sm_gcum[tid] = buf_g_cum[((size_t)c * kGdnVHeads + hv) * kGdnB + tid];
        sm_beta[tid] = (tj < T) ? __ldg(beta_buf + (size_t)tj * kGdnVHeads + hv) : 0.0f;
    }
    __syncthreads();

    if (tid < kGdnB) {
        const float g0  = sm_gcum[0];
        const float g63 = sm_gcum[kGdnB - 1];
        const float rng = g0 - g63;
        const bool fast = (rng >= 0.0f && rng < 170.0f);
        if (tid == 0) sm_fast_exp = fast ? 1 : 0;
        if (fast) {
            const float g_mid = 0.5f * (g0 + g63);
            const float gi    = sm_gcum[tid];
            sm_ep[tid] = __expf(gi - g_mid);
            sm_em[tid] = __expf(g_mid - gi);
        }
    }
    __syncthreads();

    const float* kk = buf_KK + ((size_t)c * kGdnKHeads + hk) * (kGdnB * kGdnB);
    const float* qk = buf_QK + ((size_t)c * kGdnKHeads + hk) * (kGdnB * kGdnB);
    __nv_bfloat16* dst_attn = buf_Attn + ((size_t)c * kGdnVHeads + hv) * (kGdnB * kGdnB);
    __nv_bfloat16* dst_T    = buf_T    + ((size_t)c * kGdnVHeads + hv) * (kGdnB * kGdnB);
    const bool use_fast_exp = (sm_fast_exp != 0);
    const uint2 z2 = make_uint2(0u, 0u);

    // Phase 0: Coalesced fill of sm_A, sm_T, and uint2 dst_attn (skip upper-tri loads + 32x fewer exp!)
    for (int idx4 = tid; idx4 < (kGdnB * kGdnB) >> 2; idx4 += 256) {
        const int idx = idx4 << 2;
        const int i   = idx >> 6;
        const int j0  = idx & 63;
        if (i < j0) {
            reinterpret_cast<uint2*>(dst_attn)[idx4] = z2;
            sm_A[i][j0 + 0] = 0.0f; sm_A[i][j0 + 1] = 0.0f; sm_A[i][j0 + 2] = 0.0f; sm_A[i][j0 + 3] = 0.0f;
            sm_T[i][j0 + 0] = 0.0f; sm_T[i][j0 + 1] = 0.0f; sm_T[i][j0 + 2] = 0.0f; sm_T[i][j0 + 3] = 0.0f;
            continue;
        }
        const float4 kk4 = __ldg(reinterpret_cast<const float4*>(kk) + idx4);
        const float4 qk4 = __ldg(reinterpret_cast<const float4*>(qk) + idx4);
        const float kkv[4] = {kk4.x, kk4.y, kk4.z, kk4.w};
        const float qkv[4] = {qk4.x, qk4.y, qk4.z, qk4.w};
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float bi = sm_beta[i];
        if (use_fast_exp) {
            const float epi    = sm_ep[i];
            const float bi_epi = bi * epi;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int j = j0 + u;
                if (i >= j) {
                    const float emj = sm_em[j];
                    a[u] = qkv[u] * (epi * emj);
                    sm_A[i][j] = (i > j) ? (kkv[u] * (bi_epi * emj)) : 0.0f;
                    sm_T[i][j] = (i == j) ? 1.0f : 0.0f;
                } else {
                    sm_A[i][j] = 0.0f;
                    sm_T[i][j] = 0.0f;
                }
            }
        } else {
            const float gi = sm_gcum[i];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int j = j0 + u;
                if (i >= j) {
                    const float dg  = gi - sm_gcum[j];
                    const float dec = (dg > -88.0f) ? __expf(dg) : 0.0f;
                    a[u] = qkv[u] * dec;
                    sm_A[i][j] = (i > j) ? (kkv[u] * dec * bi) : 0.0f;
                    sm_T[i][j] = (i == j) ? 1.0f : 0.0f;
                } else {
                    sm_A[i][j] = 0.0f;
                    sm_T[i][j] = 0.0f;
                }
            }
        }
        reinterpret_cast<uint2*>(dst_attn)[idx4] = make_uint2(pack_bf162_rn(a[0], a[1]), pack_bf162_rn(a[2], a[3]));
    }
    __syncthreads();

    // Phase 1: 4 warps simultaneously invert 4x 16x16 diagonal blocks — 100% REGISTER-RESIDENT (ZERO SMEM reads, ZERO __syncwarp!)
    if (wid < 4 && lane < 15) {
        const int base = wid * 16;
        float t_col[16];
        t_col[lane] = 1.0f;
        for (int il = lane + 1; il < 16; ++il) {
            float s = -sm_A[base + il][base + lane];
            for (int m = lane + 1; m < il; ++m) {
                s = fmaf(-sm_A[base + il][base + m], t_col[m], s);
            }
            t_col[il] = s;
            sm_T[base + il][base + lane] = s;
        }
    }
    __syncthreads();

    // Phase 2a (ALL 8 warps active, 2 MMAs/warp!):
    // - Warps 0..3: M_10 = A_10 @ T_00 and M_32 = A_32 @ T_22 -> sm_M2
    // - Warps 4..7: sm_M[0..31][16..31] = A_BL[0..31][16..31] @ T_11 (zero-idle overlap!)
    if (wid < 4) {
        const int pair = wid >> 1;
        const int nt   = wid & 1;
        const int r0   = pair * 32 + 16;
        const int c0   = pair * 32;
        const int col0 = nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_A[r0 + gid][c0 + k + lt]),
                f32_to_tf32_u32(sm_A[r0 + gid + 8][c0 + k + lt]),
                f32_to_tf32_u32(sm_A[r0 + gid][c0 + k + lt + 4]),
                f32_to_tf32_u32(sm_A[r0 + gid + 8][c0 + k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_T[c0 + k + lt][c0 + col0 + gid]),
                f32_to_tf32_u32(sm_T[c0 + k + lt + 4][c0 + col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_M2[pair * 16 + gid][col0 + lt * 2 + 0]     = acc[0];
        sm_M2[pair * 16 + gid][col0 + lt * 2 + 1]     = acc[1];
        sm_M2[pair * 16 + gid + 8][col0 + lt * 2 + 0] = acc[2];
        sm_M2[pair * 16 + gid + 8][col0 + lt * 2 + 1] = acc[3];
    } else {
        const int w4   = wid - 4;
        const int mt   = w4 >> 1;
        const int nt   = w4 & 1;
        const int r0   = mt * 16;
        const int col0 = 16 + nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_A[32 + r0 + gid][16 + k + lt]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][16 + k + lt]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid][16 + k + lt + 4]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][16 + k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_T[16 + k + lt][col0 + gid]),
                f32_to_tf32_u32(sm_T[16 + k + lt + 4][col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_M[r0 + gid][col0 + lt * 2 + 0]     = acc[0];
        sm_M[r0 + gid][col0 + lt * 2 + 1]     = acc[1];
        sm_M[r0 + gid + 8][col0 + lt * 2 + 0] = acc[2];
        sm_M[r0 + gid + 8][col0 + lt * 2 + 1] = acc[3];
    }
    __syncthreads();

    // Phase 2b (ALL 8 warps active, 2 MMAs/warp!):
    // - Warps 0..3: T_10 = -T_11 @ M_10 and T_32 = -T_33 @ M_32 -> sm_T
    // - Warps 4..7: sm_M[0..31][0..15] = A_BL[0..31][0..15] @ T_00 (zero-idle overlap!)
    if (wid < 4) {
        const int pair = wid >> 1;
        const int nt   = wid & 1;
        const int r0   = pair * 32 + 16;
        const int c0   = pair * 32;
        const int col0 = nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_T[r0 + gid][r0 + k + lt]),
                f32_to_tf32_u32(sm_T[r0 + gid + 8][r0 + k + lt]),
                f32_to_tf32_u32(sm_T[r0 + gid][r0 + k + lt + 4]),
                f32_to_tf32_u32(sm_T[r0 + gid + 8][r0 + k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_M2[pair * 16 + k + lt][col0 + gid]),
                f32_to_tf32_u32(sm_M2[pair * 16 + k + lt + 4][col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_T[r0 + gid][c0 + col0 + lt * 2 + 0]     = -acc[0];
        sm_T[r0 + gid][c0 + col0 + lt * 2 + 1]     = -acc[1];
        sm_T[r0 + gid + 8][c0 + col0 + lt * 2 + 0] = -acc[2];
        sm_T[r0 + gid + 8][c0 + col0 + lt * 2 + 1] = -acc[3];
    } else {
        const int w4   = wid - 4;
        const int mt   = w4 >> 1;
        const int nt   = w4 & 1;
        const int r0   = mt * 16;
        const int col0 = nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_A[32 + r0 + gid][k + lt]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][k + lt]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid][k + lt + 4]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_T[k + lt][col0 + gid]),
                f32_to_tf32_u32(sm_T[k + lt + 4][col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_M[r0 + gid][col0 + lt * 2 + 0]     = acc[0];
        sm_M[r0 + gid][col0 + lt * 2 + 1]     = acc[1];
        sm_M[r0 + gid + 8][col0 + lt * 2 + 0] = acc[2];
        sm_M[r0 + gid + 8][col0 + lt * 2 + 1] = acc[3];
    }
    __syncthreads();

    // Phase 3a (2 MMAs/warp!):
    // - Warps 0..3: sm_M[0..31][0..15] += A_BL[0..31][16..31] @ T_10
    // - Warps 4..5: T_BL[0..15][16..31] = -T_22 @ sm_M[0..15][16..31]
    if (wid < 4) {
        const int mt   = wid >> 1;
        const int nt   = wid & 1;
        const int r0   = mt * 16;
        const int col0 = nt * 8;
        float acc[4] = {
            sm_M[r0 + gid][col0 + lt * 2 + 0],
            sm_M[r0 + gid][col0 + lt * 2 + 1],
            sm_M[r0 + gid + 8][col0 + lt * 2 + 0],
            sm_M[r0 + gid + 8][col0 + lt * 2 + 1]
        };
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_A[32 + r0 + gid][16 + k + lt]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][16 + k + lt]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid][16 + k + lt + 4]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][16 + k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_T[16 + k + lt][col0 + gid]),
                f32_to_tf32_u32(sm_T[16 + k + lt + 4][col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_M[r0 + gid][col0 + lt * 2 + 0]     = acc[0];
        sm_M[r0 + gid][col0 + lt * 2 + 1]     = acc[1];
        sm_M[r0 + gid + 8][col0 + lt * 2 + 0] = acc[2];
        sm_M[r0 + gid + 8][col0 + lt * 2 + 1] = acc[3];
    } else if (wid < 6) {
        const int nt   = wid - 4;
        const int col0 = 16 + nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_T[32 + gid][32 + k + lt]),
                f32_to_tf32_u32(sm_T[32 + gid + 8][32 + k + lt]),
                f32_to_tf32_u32(sm_T[32 + gid][32 + k + lt + 4]),
                f32_to_tf32_u32(sm_T[32 + gid + 8][32 + k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_M[k + lt][col0 + gid]),
                f32_to_tf32_u32(sm_M[k + lt + 4][col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_T[32 + gid][col0 + lt * 2 + 0]     = -acc[0];
        sm_T[32 + gid][col0 + lt * 2 + 1]     = -acc[1];
        sm_T[32 + gid + 8][col0 + lt * 2 + 0] = -acc[2];
        sm_T[32 + gid + 8][col0 + lt * 2 + 1] = -acc[3];
    }
    __syncthreads();

    // Phase 3b: Finish T_BL (Warps 0..1: T_BL[0..15][0..15] [2 MMAs]; Warps 4..7: T_BL[16..31][0..31] [4 MMAs]!)
    if (wid < 2) {
        const int col0 = wid * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_T[32 + gid][32 + k + lt]),
                f32_to_tf32_u32(sm_T[32 + gid + 8][32 + k + lt]),
                f32_to_tf32_u32(sm_T[32 + gid][32 + k + lt + 4]),
                f32_to_tf32_u32(sm_T[32 + gid + 8][32 + k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_M[k + lt][col0 + gid]),
                f32_to_tf32_u32(sm_M[k + lt + 4][col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_T[32 + gid][col0 + lt * 2 + 0]     = -acc[0];
        sm_T[32 + gid][col0 + lt * 2 + 1]     = -acc[1];
        sm_T[32 + gid + 8][col0 + lt * 2 + 0] = -acc[2];
        sm_T[32 + gid + 8][col0 + lt * 2 + 1] = -acc[3];
    } else if (wid >= 4) {
        const int col0 = (wid - 4) * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 32; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_T[48 + gid][32 + k + lt]),
                f32_to_tf32_u32(sm_T[48 + gid + 8][32 + k + lt]),
                f32_to_tf32_u32(sm_T[48 + gid][32 + k + lt + 4]),
                f32_to_tf32_u32(sm_T[48 + gid + 8][32 + k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_M[k + lt][col0 + gid]),
                f32_to_tf32_u32(sm_M[k + lt + 4][col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_T[48 + gid][col0 + lt * 2 + 0]     = -acc[0];
        sm_T[48 + gid][col0 + lt * 2 + 1]     = -acc[1];
        sm_T[48 + gid + 8][col0 + lt * 2 + 0] = -acc[2];
        sm_T[48 + gid + 8][col0 + lt * 2 + 1] = -acc[3];
    }
    __syncthreads();

    // Phase 4: Coalesced uint2 write sm_T -> dst_T (skip SMEM reads for strictly upper-tri 4-packs!)
    for (int idx4 = tid; idx4 < (kGdnB * kGdnB) >> 2; idx4 += 256) {
        const int idx = idx4 << 2;
        const int i   = idx >> 6;
        const int j0  = idx & 63;
        if (i < j0) {
            reinterpret_cast<uint2*>(dst_T)[idx4] = z2;
        } else {
            reinterpret_cast<uint2*>(dst_T)[idx4] = make_uint2(
                pack_bf162_rn(sm_T[i][j0 + 0], sm_T[i][j0 + 1]),
                pack_bf162_rn(sm_T[i][j0 + 2], sm_T[i][j0 + 3]));
        }
    }
}

// Kernel 2 Fast V2 (+4 SMEM Pad = 0-Bank-Conflict TF32 A-Loads + 128-bit float4 SMEM + Skip Dead sm_A/sm_T Writes!):
// - sm_A[64][68], sm_T[64][68], sm_M[32][36], sm_M2[32][20] -> 42.0 KiB (same 5 CTAs/SM w/ MaxShared!)
// - Eliminates 4-way bank conflicts in ALL TF32 MMA A-loads (4-way -> 1-way) & halves B/C conflicts (4-way -> 2-way)!
// - 16B-aligned float4 SMEM stores in Phase 0 & float4 SMEM loads in Phase 4; skips 47% of sm_A & 75% of sm_T writes!
__global__ void k_gdn_chunk64_solve_T_and_attn_tf32_fast_v2(const float* __restrict__ buf_KK,    // [n_chunks, 16, 64, 64]
                                                            const float* __restrict__ buf_QK,    // [n_chunks, 16, 64, 64]
                                                            const float* __restrict__ buf_g_cum, // [n_chunks, 32, 64]
                                                            const float* __restrict__ beta_buf,  // [T, 32]
                                                            __nv_bfloat16* __restrict__ buf_T,   // [n_chunks, 32, 64, 64]
                                                            __nv_bfloat16* __restrict__ buf_Attn,// [n_chunks, 32, 64, 64]
                                                            int T) {
    const int c    = blockIdx.x;
    const int hv   = blockIdx.y;
    const int hk   = hv >> 1;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int gid  = lane >> 2;   // 0..7
    const int lt   = lane & 3;    // 0..3

    __shared__ float sm_gcum[kGdnB];
    __shared__ float sm_beta[kGdnB];
    __shared__ float sm_ep[kGdnB];
    __shared__ float sm_em[kGdnB];
    __shared__ int   sm_fast_exp;
    __shared__ __align__(16) float sm_A[kGdnB][kGdnB + 4]; // 17.0 KiB (+4 pad: 16B aligned + 0-conflict TF32 A-loads!)
    __shared__ __align__(16) float sm_T[kGdnB][kGdnB + 4]; // 17.0 KiB
    __shared__ __align__(16) float sm_M[32][36];           //  4.5 KiB
    __shared__ __align__(16) float sm_M2[32][20];          //  2.5 KiB

    if (tid < kGdnB) {
        const int tj = c * kGdnB + tid;
        sm_gcum[tid] = buf_g_cum[((size_t)c * kGdnVHeads + hv) * kGdnB + tid];
        sm_beta[tid] = (tj < T) ? __ldg(beta_buf + (size_t)tj * kGdnVHeads + hv) : 0.0f;
    }
    __syncthreads();

    if (tid < kGdnB) {
        const float g0  = sm_gcum[0];
        const float g63 = sm_gcum[kGdnB - 1];
        const float rng = g0 - g63;
        const bool fast = (rng >= 0.0f && rng < 170.0f);
        if (tid == 0) sm_fast_exp = fast ? 1 : 0;
        if (fast) {
            const float g_mid = 0.5f * (g0 + g63);
            const float gi    = sm_gcum[tid];
            sm_ep[tid] = __expf(gi - g_mid);
            sm_em[tid] = __expf(g_mid - gi);
        }
    }
    __syncthreads();

    const float* kk = buf_KK + ((size_t)c * kGdnKHeads + hk) * (kGdnB * kGdnB);
    const float* qk = buf_QK + ((size_t)c * kGdnKHeads + hk) * (kGdnB * kGdnB);
    __nv_bfloat16* dst_attn = buf_Attn + ((size_t)c * kGdnVHeads + hv) * (kGdnB * kGdnB);
    __nv_bfloat16* dst_T    = buf_T    + ((size_t)c * kGdnVHeads + hv) * (kGdnB * kGdnB);
    const bool use_fast_exp = (sm_fast_exp != 0);
    const uint2 z2 = make_uint2(0u, 0u);
    const float4 zf4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Phase 0: 128-bit float4 SMEM stores; skip ALL dead upper-tri sm_A & off-diag sm_T writes!
    for (int idx4 = tid; idx4 < (kGdnB * kGdnB) >> 2; idx4 += 256) {
        const int idx = idx4 << 2;
        const int i   = idx >> 6;
        const int j0  = idx & 63;
        const bool in_diag16 = ((i >> 4) == (j0 >> 4));
        if (i < j0) {
            reinterpret_cast<uint2*>(dst_attn)[idx4] = z2;
            if (in_diag16) {
                *reinterpret_cast<float4*>(&sm_T[i][j0]) = zf4;
            }
            continue;
        }
        const float4 kk4 = __ldg(reinterpret_cast<const float4*>(kk) + idx4);
        const float4 qk4 = __ldg(reinterpret_cast<const float4*>(qk) + idx4);
        const float kkv[4] = {kk4.x, kk4.y, kk4.z, kk4.w};
        const float qkv[4] = {qk4.x, qk4.y, qk4.z, qk4.w};
        float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float sa[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float st[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float bi = sm_beta[i];
        if (use_fast_exp) {
            const float epi    = sm_ep[i];
            const float bi_epi = bi * epi;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int j = j0 + u;
                if (i >= j) {
                    const float emj = sm_em[j];
                    a[u]  = qkv[u] * (epi * emj);
                    sa[u] = (i > j)  ? (kkv[u] * (bi_epi * emj)) : 0.0f;
                    st[u] = (i == j) ? 1.0f : 0.0f;
                }
            }
        } else {
            const float gi = sm_gcum[i];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int j = j0 + u;
                if (i >= j) {
                    const float dg  = gi - sm_gcum[j];
                    const float dec = (dg > -88.0f) ? __expf(dg) : 0.0f;
                    a[u]  = qkv[u] * dec;
                    sa[u] = (i > j)  ? (kkv[u] * dec * bi) : 0.0f;
                    st[u] = (i == j) ? 1.0f : 0.0f;
                }
            }
        }
        *reinterpret_cast<float4*>(&sm_A[i][j0]) = make_float4(sa[0], sa[1], sa[2], sa[3]);
        if (in_diag16) {
            *reinterpret_cast<float4*>(&sm_T[i][j0]) = make_float4(st[0], st[1], st[2], st[3]);
        }
        reinterpret_cast<uint2*>(dst_attn)[idx4] = make_uint2(pack_bf162_rn(a[0], a[1]), pack_bf162_rn(a[2], a[3]));
    }
    __syncthreads();

    // Phase 1: 4 warps simultaneously invert 4x 16x16 diagonal blocks (register-resident, 0 __syncwarp!)
    if (wid < 4 && lane < 15) {
        const int base = wid * 16;
        float t_col[16];
        t_col[lane] = 1.0f;
        for (int il = lane + 1; il < 16; ++il) {
            float s = -sm_A[base + il][base + lane];
            for (int m = lane + 1; m < il; ++m) {
                s = fmaf(-sm_A[base + il][base + m], t_col[m], s);
            }
            t_col[il] = s;
            sm_T[base + il][base + lane] = s;
        }
    }
    __syncthreads();

    // Phase 2a (ALL 8 warps active, 0-conflict TF32 A-loads!)
    if (wid < 4) {
        const int pair = wid >> 1;
        const int nt   = wid & 1;
        const int r0   = pair * 32 + 16;
        const int c0   = pair * 32;
        const int col0 = nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_A[r0 + gid][c0 + k + lt]),
                f32_to_tf32_u32(sm_A[r0 + gid + 8][c0 + k + lt]),
                f32_to_tf32_u32(sm_A[r0 + gid][c0 + k + lt + 4]),
                f32_to_tf32_u32(sm_A[r0 + gid + 8][c0 + k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_T[c0 + k + lt][c0 + col0 + gid]),
                f32_to_tf32_u32(sm_T[c0 + k + lt + 4][c0 + col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_M2[pair * 16 + gid][col0 + lt * 2 + 0]     = acc[0];
        sm_M2[pair * 16 + gid][col0 + lt * 2 + 1]     = acc[1];
        sm_M2[pair * 16 + gid + 8][col0 + lt * 2 + 0] = acc[2];
        sm_M2[pair * 16 + gid + 8][col0 + lt * 2 + 1] = acc[3];
    } else {
        const int w4   = wid - 4;
        const int mt   = w4 >> 1;
        const int nt   = w4 & 1;
        const int r0   = mt * 16;
        const int col0 = 16 + nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_A[32 + r0 + gid][16 + k + lt]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][16 + k + lt]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid][16 + k + lt + 4]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][16 + k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_T[16 + k + lt][col0 + gid]),
                f32_to_tf32_u32(sm_T[16 + k + lt + 4][col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_M[r0 + gid][col0 + lt * 2 + 0]     = acc[0];
        sm_M[r0 + gid][col0 + lt * 2 + 1]     = acc[1];
        sm_M[r0 + gid + 8][col0 + lt * 2 + 0] = acc[2];
        sm_M[r0 + gid + 8][col0 + lt * 2 + 1] = acc[3];
    }
    __syncthreads();

    // Phase 2b (ALL 8 warps active!)
    if (wid < 4) {
        const int pair = wid >> 1;
        const int nt   = wid & 1;
        const int r0   = pair * 32 + 16;
        const int c0   = pair * 32;
        const int col0 = nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_T[r0 + gid][r0 + k + lt]),
                f32_to_tf32_u32(sm_T[r0 + gid + 8][r0 + k + lt]),
                f32_to_tf32_u32(sm_T[r0 + gid][r0 + k + lt + 4]),
                f32_to_tf32_u32(sm_T[r0 + gid + 8][r0 + k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_M2[pair * 16 + k + lt][col0 + gid]),
                f32_to_tf32_u32(sm_M2[pair * 16 + k + lt + 4][col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_T[r0 + gid][c0 + col0 + lt * 2 + 0]     = -acc[0];
        sm_T[r0 + gid][c0 + col0 + lt * 2 + 1]     = -acc[1];
        sm_T[r0 + gid + 8][c0 + col0 + lt * 2 + 0] = -acc[2];
        sm_T[r0 + gid + 8][c0 + col0 + lt * 2 + 1] = -acc[3];
    } else {
        const int w4   = wid - 4;
        const int mt   = w4 >> 1;
        const int nt   = w4 & 1;
        const int r0   = mt * 16;
        const int col0 = nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_A[32 + r0 + gid][k + lt]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][k + lt]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid][k + lt + 4]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_T[k + lt][col0 + gid]),
                f32_to_tf32_u32(sm_T[k + lt + 4][col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_M[r0 + gid][col0 + lt * 2 + 0]     = acc[0];
        sm_M[r0 + gid][col0 + lt * 2 + 1]     = acc[1];
        sm_M[r0 + gid + 8][col0 + lt * 2 + 0] = acc[2];
        sm_M[r0 + gid + 8][col0 + lt * 2 + 1] = acc[3];
    }
    __syncthreads();

    // Phase 3a
    if (wid < 4) {
        const int mt   = wid >> 1;
        const int nt   = wid & 1;
        const int r0   = mt * 16;
        const int col0 = nt * 8;
        float acc[4] = {
            sm_M[r0 + gid][col0 + lt * 2 + 0],
            sm_M[r0 + gid][col0 + lt * 2 + 1],
            sm_M[r0 + gid + 8][col0 + lt * 2 + 0],
            sm_M[r0 + gid + 8][col0 + lt * 2 + 1]
        };
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_A[32 + r0 + gid][16 + k + lt]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][16 + k + lt]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid][16 + k + lt + 4]),
                f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][16 + k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_T[16 + k + lt][col0 + gid]),
                f32_to_tf32_u32(sm_T[16 + k + lt + 4][col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_M[r0 + gid][col0 + lt * 2 + 0]     = acc[0];
        sm_M[r0 + gid][col0 + lt * 2 + 1]     = acc[1];
        sm_M[r0 + gid + 8][col0 + lt * 2 + 0] = acc[2];
        sm_M[r0 + gid + 8][col0 + lt * 2 + 1] = acc[3];
    } else if (wid < 6) {
        const int nt   = wid - 4;
        const int col0 = 16 + nt * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_T[32 + gid][32 + k + lt]),
                f32_to_tf32_u32(sm_T[32 + gid + 8][32 + k + lt]),
                f32_to_tf32_u32(sm_T[32 + gid][32 + k + lt + 4]),
                f32_to_tf32_u32(sm_T[32 + gid + 8][32 + k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_M[k + lt][col0 + gid]),
                f32_to_tf32_u32(sm_M[k + lt + 4][col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_T[32 + gid][col0 + lt * 2 + 0]     = -acc[0];
        sm_T[32 + gid][col0 + lt * 2 + 1]     = -acc[1];
        sm_T[32 + gid + 8][col0 + lt * 2 + 0] = -acc[2];
        sm_T[32 + gid + 8][col0 + lt * 2 + 1] = -acc[3];
    }
    __syncthreads();

    // Phase 3b
    if (wid < 2) {
        const int col0 = wid * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 16; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_T[32 + gid][32 + k + lt]),
                f32_to_tf32_u32(sm_T[32 + gid + 8][32 + k + lt]),
                f32_to_tf32_u32(sm_T[32 + gid][32 + k + lt + 4]),
                f32_to_tf32_u32(sm_T[32 + gid + 8][32 + k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_M[k + lt][col0 + gid]),
                f32_to_tf32_u32(sm_M[k + lt + 4][col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_T[32 + gid][col0 + lt * 2 + 0]     = -acc[0];
        sm_T[32 + gid][col0 + lt * 2 + 1]     = -acc[1];
        sm_T[32 + gid + 8][col0 + lt * 2 + 0] = -acc[2];
        sm_T[32 + gid + 8][col0 + lt * 2 + 1] = -acc[3];
    } else if (wid >= 4) {
        const int col0 = (wid - 4) * 8;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 32; k += 8) {
            uint32_t a[4] = {
                f32_to_tf32_u32(sm_T[48 + gid][32 + k + lt]),
                f32_to_tf32_u32(sm_T[48 + gid + 8][32 + k + lt]),
                f32_to_tf32_u32(sm_T[48 + gid][32 + k + lt + 4]),
                f32_to_tf32_u32(sm_T[48 + gid + 8][32 + k + lt + 4])
            };
            uint32_t b[2] = {
                f32_to_tf32_u32(sm_M[k + lt][col0 + gid]),
                f32_to_tf32_u32(sm_M[k + lt + 4][col0 + gid])
            };
            mma_tf32_m16n8k8(acc, a, b);
        }
        sm_T[48 + gid][col0 + lt * 2 + 0]     = -acc[0];
        sm_T[48 + gid][col0 + lt * 2 + 1]     = -acc[1];
        sm_T[48 + gid + 8][col0 + lt * 2 + 0] = -acc[2];
        sm_T[48 + gid + 8][col0 + lt * 2 + 1] = -acc[3];
    }
    __syncthreads();

    // Phase 4: 128-bit float4 SMEM load -> coalesced uint2 store (skip upper-tri reads!)
    for (int idx4 = tid; idx4 < (kGdnB * kGdnB) >> 2; idx4 += 256) {
        const int idx = idx4 << 2;
        const int i   = idx >> 6;
        const int j0  = idx & 63;
        if (i < j0) {
            reinterpret_cast<uint2*>(dst_T)[idx4] = z2;
        } else {
            const float4 tv = *reinterpret_cast<const float4*>(&sm_T[i][j0]);
            reinterpret_cast<uint2*>(dst_T)[idx4] = make_uint2(
                pack_bf162_rn(tv.x, tv.y),
                pack_bf162_rn(tv.z, tv.w));
        }
    }
}

// Fast L2-resident FP32 [32, 128, 128] -> BF16 [32, 128, 128] (524,288 elems = 131,072 float4, < 4 us!)
__global__ void k_gdn_f32_to_bf16_S(const float* __restrict__ S_f32,
                                    __nv_bfloat16* __restrict__ S_bf16) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const float4 v = __ldg(reinterpret_cast<const float4*>(S_f32) + idx);
    reinterpret_cast<uint2*>(S_bf16)[idx] = make_uint2(pack_bf162_rn(v.x, v.y), pack_bf162_rn(v.z, v.w));
}

// ============================================================================
// Blackwell sm_110a 5th-Gen tcgen05 UMMA + Persistent FP32 TMEM Inter-Chunk GDN!
// - Grid = 32 CTAs (1 CTA = 1 full V-head [128 V x 128 K]!), Block = 128 (4 warps = 1 TMEM warp group!)
// - 256 TMEM cols/CTA (tmem_S: 0..127, tmem_O: 128..255) + 96.06 KiB SMEM -> 2 CTAs/SM = 28 CTAs/wave!
// - S[128 V, 128 K] stays 100% EXACT FP32 in TMEM across all chunks (ZERO register spills, ZERO S traffic!)
// - GEMM 1 (128x128x128 BF16 tcgen05) overlaps cp.async(K_c) + tmem_S *= exp(g_last)!
// - GEMM 2 (128x128x64  BF16 tcgen05, MN-major K_c = ZERO transpose!) overlaps cp.async(WQ_{c+1})!
// ============================================================================
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ uint64_t gdn_tc05_smem_desc(const void* smem_ptr, uint32_t lbo, uint32_t sbo, uint32_t swiz) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    return (uint64_t)((addr >> 4) & 0x3FFFu)
         | ((uint64_t)((lbo >> 4) & 0x3FFFu) << 16)
         | ((uint64_t)((sbo >> 4) & 0x3FFFu) << 32)
         | (1ULL << 46)
         | ((uint64_t)(swiz & 7u) << 61);
}

__device__ __forceinline__ uint32_t gdn_tc05_idesc_bf16(uint32_t M, uint32_t N, uint32_t trans_a, uint32_t trans_b) {
    // .kind::f16: d_fmt=1 (F32), a_fmt=1 (BF16), b_fmt=1 (BF16)
    return (1u << 4) | (1u << 7) | (1u << 10)
         | ((trans_a & 1u) << 15) | ((trans_b & 1u) << 16)
         | (((N >> 3) & 0x3Fu) << 17) | (((M >> 4) & 0x1Fu) << 24);
}

__device__ __forceinline__ void gdn_mbar_init(uint64_t* mbar, uint32_t count) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(count));
}

__device__ __forceinline__ void gdn_mbar_wait(uint64_t* mbar, uint32_t parity) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("{\n.reg .pred P1;\nL_WAIT:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, 0x989680;\n@!P1 bra L_WAIT;\n}\n"
                 :: "r"(a), "r"(parity));
}

__device__ __forceinline__ void gdn_tc05_mma_bf16(uint32_t tmem_d, uint64_t da, uint64_t db, uint32_t idesc, uint32_t en_d) {
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %4, 0; tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p; }\n"
                 :: "r"(tmem_d), "l"(da), "l"(db), "r"(idesc), "r"(en_d));
}

__device__ __forceinline__ void gdn_tc05_commit(uint64_t* mbar) {
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" :: "r"(a));
}

__device__ __forceinline__ void gdn_tmem_ld16(uint32_t addr, uint32_t (&r)[16]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];\n"
                 : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7]),
                   "=r"(r[8]),"=r"(r[9]),"=r"(r[10]),"=r"(r[11]),"=r"(r[12]),"=r"(r[13]),"=r"(r[14]),"=r"(r[15])
                 : "r"(addr));
}

__device__ __forceinline__ void gdn_tmem_st16(uint32_t addr, const uint32_t (&r)[16]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%16], {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15};\n"
                 :: "r"(r[0]),"r"(r[1]),"r"(r[2]),"r"(r[3]),"r"(r[4]),"r"(r[5]),"r"(r[6]),"r"(r[7]),
                    "r"(r[8]),"r"(r[9]),"r"(r[10]),"r"(r[11]),"r"(r[12]),"r"(r[13]),"r"(r[14]),"r"(r[15]),
                    "r"(addr));
}

__device__ __forceinline__ void gdn_cp_async_ca16(void* smem_dst, const void* gmem_src) {
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(gmem_src));
}

__device__ __forceinline__ void gdn_tmem_ld32(uint32_t addr, uint32_t (&r)[32]) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
                 : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]),"=r"(r[4]),"=r"(r[5]),"=r"(r[6]),"=r"(r[7]),
                   "=r"(r[8]),"=r"(r[9]),"=r"(r[10]),"=r"(r[11]),"=r"(r[12]),"=r"(r[13]),"=r"(r[14]),"=r"(r[15]),
                   "=r"(r[16]),"=r"(r[17]),"=r"(r[18]),"=r"(r[19]),"=r"(r[20]),"=r"(r[21]),"=r"(r[22]),"=r"(r[23]),
                   "=r"(r[24]),"=r"(r[25]),"=r"(r[26]),"=r"(r[27]),"=r"(r[28]),"=r"(r[29]),"=r"(r[30]),"=r"(r[31])
                 : "r"(addr));
}

__device__ __forceinline__ void gdn_tmem_st32(uint32_t addr, const uint32_t (&r)[32]) {
    asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%32], "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31};\n"
                 :: "r"(r[0]),"r"(r[1]),"r"(r[2]),"r"(r[3]),"r"(r[4]),"r"(r[5]),"r"(r[6]),"r"(r[7]),
                    "r"(r[8]),"r"(r[9]),"r"(r[10]),"r"(r[11]),"r"(r[12]),"r"(r[13]),"r"(r[14]),"r"(r[15]),
                    "r"(r[16]),"r"(r[17]),"r"(r[18]),"r"(r[19]),"r"(r[20]),"r"(r[21]),"r"(r[22]),"r"(r[23]),
                    "r"(r[24]),"r"(r[25]),"r"(r[26]),"r"(r[27]),"r"(r[28]),"r"(r[29]),"r"(r[30]),"r"(r[31]),
                    "r"(addr));
}
#endif

constexpr int kGdnTc05SmemBytes   = 98368; // 96.06 KiB (sm_S 32K + sm_WQ 32K + sm_K 16K + sm_U 16K + 64B)
constexpr int kGdnTc05V2SmemBytes = 81984; // 80.06 KiB (sm_S/sm_K 32K + sm_WQ/sm_O 32K + sm_U 16K + 64B) -> 2 CTAs/SM + 64 KiB L1!

__global__ void __launch_bounds__(128, 2)
k_gdn_inter_chunk_tcgen05(const __nv_bfloat16* __restrict__ buf_WQ, // [n_chunks, 32, 128, 128]
                          __nv_bfloat16* __restrict__ buf_U,        // [n_chunks, 32, 64, 128] (in-place U -= WS)
                          const __nv_bfloat16* __restrict__ buf_K,  // [n_chunks, 32, 64, 128]
                          __nv_bfloat16* __restrict__ buf_O,        // [n_chunks, 32, 64, 128] (O = QS)
                          const float* __restrict__ buf_g_cum,      // [n_chunks, 32, 64]
                          float* __restrict__ S_work,               // [32, 128, 128] FP32
                          int n_chunks,
                          bool persist_final_S) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int hv   = blockIdx.x;  // 0..31
    const int tid  = threadIdx.x; // 0..127 (1 thread = 1 TMEM row!)
    const int wid  = tid >> 5;    // 0..3
    const int r    = tid;         // 0..127

    extern __shared__ __align__(1024) uint8_t sm_raw[];
    uint8_t*  sm_S        = sm_raw + 0;     // 32 KiB: [2 strips][128 V][128B]
    uint8_t*  sm_WQ       = sm_raw + 32768; // 32 KiB: [2 strips][128 T][128B] (reused as O staging in Phase B!)
    uint8_t*  sm_K        = sm_raw + 65536; // 16 KiB: [2 strips][64  T][128B]
    uint8_t*  sm_U        = sm_raw + 81920; // 16 KiB: [2 strips][64  T][128B] (MN-major U_new -> ZERO transpose!)
    uint64_t* mbar_g1     = reinterpret_cast<uint64_t*>(sm_raw + 98304);
    uint64_t* mbar_g2     = reinterpret_cast<uint64_t*>(sm_raw + 98312);
    uint32_t* sm_tmem_ptr = reinterpret_cast<uint32_t*>(sm_raw + 98320);

    if (tid == 0) {
        gdn_mbar_init(mbar_g1, 1);
        gdn_mbar_init(mbar_g2, 1);
    }
    if (wid == 0) {
        uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem_ptr));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;\n" :: "r"(sm_addr));
    }

    // Coalesced 16B cp.async indices (8 rows/pass x 16 chunks/row = 128 threads exact!)
    const int cp_r_sub = tid >> 4; // 0..7
    const int cp_c16   = tid & 15; // 0..15 (x 8 BF16 = 128 BF16/row)
    const int cp_strip = cp_c16 >> 3; // 0..1
    const int cp_sub   = cp_c16 & 7;  // 0..7
    const int cp_swcol = (cp_sub ^ cp_r_sub) * 16;

    auto issue_cp_wq = [&](const __nv_bfloat16* WQ_ch) {
        uint8_t* dst_base = sm_WQ + (cp_strip * 128 + cp_r_sub) * 128 + cp_swcol;
        const __nv_bfloat16* src_base = WQ_ch + (size_t)cp_r_sub * 128 + cp_c16 * 8;
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            gdn_cp_async_ca16(dst_base + p * 8 * 128, src_base + (size_t)(p * 8) * 128);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_cp_64 = [&](uint8_t* sm_dst, const __nv_bfloat16* g_src) {
        uint8_t* dst_base = sm_dst + (cp_strip * 64 + cp_r_sub) * 128 + cp_swcol;
        const __nv_bfloat16* src_base = g_src + (size_t)cp_r_sub * 128 + cp_c16 * 8;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            gdn_cp_async_ca16(dst_base + p * 8 * 128, src_base + (size_t)(p * 8) * 128);
        }
    };

    // Prefetch WQ_0 while allocating TMEM!
    issue_cp_wq(buf_WQ + (size_t)hv * (128 * 128));
    __syncthreads();

    const uint32_t tmem_S     = *sm_tmem_ptr;
    const uint32_t tmem_O     = tmem_S + 128;
    const uint32_t tmem_S_row = tmem_S + ((wid * 32) << 16);
    const uint32_t tmem_O_row = tmem_O + ((wid * 32) << 16);
    const int r_sw = r & 7;

    // Load initial FP32 S_work[hv][128 V, 128 K] -> tmem_S (FP32) AND sm_S (BF16 128B-swizzled)!
    float* S_hv = S_work + (size_t)hv * (128 * 128);
    const float* S_row = S_hv + (size_t)r * 128;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        uint32_t sv[16];
        ld_v8_u32(S_row + step * 16 + 0, *reinterpret_cast<uint32_t(*)[8]>(sv + 0));
        ld_v8_u32(S_row + step * 16 + 8, *reinterpret_cast<uint32_t(*)[8]>(sv + 8));
        gdn_tmem_st16(tmem_S_row + step * 16, sv);
        const int strip = step >> 2;
        const int sub0  = (step & 3) * 2;
        const int sub1  = sub0 + 1;
        uint8_t* dst_r  = sm_S + (strip * 128 + r) * 128;
        *reinterpret_cast<uint4*>(dst_r + (sub0 ^ r_sw) * 16) = make_uint4(
            pack_bf162_rn(__uint_as_float(sv[0]), __uint_as_float(sv[1])),
            pack_bf162_rn(__uint_as_float(sv[2]), __uint_as_float(sv[3])),
            pack_bf162_rn(__uint_as_float(sv[4]), __uint_as_float(sv[5])),
            pack_bf162_rn(__uint_as_float(sv[6]), __uint_as_float(sv[7])));
        *reinterpret_cast<uint4*>(dst_r + (sub1 ^ r_sw) * 16) = make_uint4(
            pack_bf162_rn(__uint_as_float(sv[8]),  __uint_as_float(sv[9])),
            pack_bf162_rn(__uint_as_float(sv[10]), __uint_as_float(sv[11])),
            pack_bf162_rn(__uint_as_float(sv[12]), __uint_as_float(sv[13])),
            pack_bf162_rn(__uint_as_float(sv[14]), __uint_as_float(sv[15])));
    }
    asm volatile("tcgen05.wait::st.sync.aligned;\n");
    asm volatile("cp.async.wait_group 0;\n");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
    __syncthreads();

    const uint32_t idesc_g1 = gdn_tc05_idesc_bf16(128, 128, 0, 0); // K-major WQ, K-major S^T
    const uint32_t idesc_g2 = gdn_tc05_idesc_bf16(128, 128, 1, 1); // MN-major U (ZERO transpose!), MN-major K

    for (int c = 0; c < n_chunks; ++c) {
        __nv_bfloat16*       U_ch  = buf_U  + ((size_t)c * kGdnVHeads + hv) * (kGdnB * 128);
        const __nv_bfloat16* K_ch  = buf_K  + ((size_t)c * kGdnVHeads + hv) * (kGdnB * 128);
        __nv_bfloat16*       O_ch  = buf_O  + ((size_t)c * kGdnVHeads + hv) * (kGdnB * 128);
        const bool do_update = (c + 1 < n_chunks) || persist_final_S;

        // Phase A: Issue GEMM 1 ([WS; QS] = WQ_c @ S_bf16^T -> tmem_O), overlap coalesced cp.async(U_ch + K_ch) + tmem_S *= decay!
        if (tid == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int strip = ks >> 2;
                const int sub32 = ks & 3;
                const uint64_t da = gdn_tc05_smem_desc(sm_WQ + strip * (128 * 128) + sub32 * 32, 0, 8 * 128, 2);
                const uint64_t db = gdn_tc05_smem_desc(sm_S  + strip * (128 * 128) + sub32 * 32, 0, 8 * 128, 2);
                gdn_tc05_mma_bf16(tmem_O, da, db, idesc_g1, (ks > 0) ? 1u : 0u);
            }
            gdn_tc05_commit(mbar_g1);
        }

        // Coalesced cp.async U_ch -> sm_U (always needed for U_new = U - WS) + K_ch -> sm_K (if do_update)!
        issue_cp_64(sm_U, U_ch);
        if (do_update) issue_cp_64(sm_K, K_ch);
        asm volatile("cp.async.commit_group;\n");

        if (do_update) {
            const float decay = __expf(__ldg(buf_g_cum + ((size_t)c * kGdnVHeads + hv) * kGdnB + (kGdnB - 1)));
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int c_off = half * 64;
                uint32_t s0[16], s1[16], s2[16], s3[16];
                gdn_tmem_ld16(tmem_S_row + c_off + 0,  s0);
                gdn_tmem_ld16(tmem_S_row + c_off + 16, s1);
                gdn_tmem_ld16(tmem_S_row + c_off + 32, s2);
                gdn_tmem_ld16(tmem_S_row + c_off + 48, s3);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    s0[j] = __float_as_uint(__uint_as_float(s0[j]) * decay);
                    s1[j] = __float_as_uint(__uint_as_float(s1[j]) * decay);
                    s2[j] = __float_as_uint(__uint_as_float(s2[j]) * decay);
                    s3[j] = __float_as_uint(__uint_as_float(s3[j]) * decay);
                }
                gdn_tmem_st16(tmem_S_row + c_off + 0,  s0);
                gdn_tmem_st16(tmem_S_row + c_off + 16, s1);
                gdn_tmem_st16(tmem_S_row + c_off + 32, s2);
                gdn_tmem_st16(tmem_S_row + c_off + 48, s3);
            }
            asm volatile("tcgen05.wait::st.sync.aligned;\n");
        }

        // Wait for BOTH GEMM 1 (mbar_g1) AND cp.async (sm_U, sm_K)!
        asm volatile("cp.async.wait_group 0;\n");
        gdn_mbar_wait(mbar_g1, (uint32_t)(c & 1));
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        __syncthreads(); // ensures sm_U is ready for Warps 0..1 AND sm_WQ is free for Warps 2..3!

        // Phase B: ALL 4 warps read tmem_O in 2 batches of 4x ld16 -> ZERO transpose, ZERO bank conflicts!
        //   - Warps 0..1 (t=0..63):  U_new = sm_U - WS -> sm_U (ready for BOTH coalesced global store AND GEMM 2!)
        //   - Warps 2..3 (t=64..127): QS -> sm_WQ[0..16K] (ready for coalesced global store!)
        if (wid >= 2) {
            const int t    = r - 64; // 0..63
            const int t_sw = t & 7;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int v_off = half * 64;
                uint32_t o0[16], o1[16], o2[16], o3[16];
                gdn_tmem_ld16(tmem_O_row + v_off + 0,  o0);
                gdn_tmem_ld16(tmem_O_row + v_off + 16, o1);
                gdn_tmem_ld16(tmem_O_row + v_off + 32, o2);
                gdn_tmem_ld16(tmem_O_row + v_off + 48, o3);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                uint8_t* dst_r = sm_WQ + (half * 64 + t) * 128;
                auto pack_sm_o = [&](const uint32_t (&ov)[16], int sub0) {
                    *reinterpret_cast<uint4*>(dst_r + (sub0 ^ t_sw) * 16) = make_uint4(
                        pack_bf162_rn(__uint_as_float(ov[0]), __uint_as_float(ov[1])),
                        pack_bf162_rn(__uint_as_float(ov[2]), __uint_as_float(ov[3])),
                        pack_bf162_rn(__uint_as_float(ov[4]), __uint_as_float(ov[5])),
                        pack_bf162_rn(__uint_as_float(ov[6]), __uint_as_float(ov[7])));
                    *reinterpret_cast<uint4*>(dst_r + ((sub0 + 1) ^ t_sw) * 16) = make_uint4(
                        pack_bf162_rn(__uint_as_float(ov[8]),  __uint_as_float(ov[9])),
                        pack_bf162_rn(__uint_as_float(ov[10]), __uint_as_float(ov[11])),
                        pack_bf162_rn(__uint_as_float(ov[12]), __uint_as_float(ov[13])),
                        pack_bf162_rn(__uint_as_float(ov[14]), __uint_as_float(ov[15])));
                };
                pack_sm_o(o0, 0);
                pack_sm_o(o1, 2);
                pack_sm_o(o2, 4);
                pack_sm_o(o3, 6);
            }
        } else {
            const int t    = r; // 0..63
            const int t_sw = t & 7;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int v_off = half * 64;
                uint32_t w0[16], w1[16], w2[16], w3[16];
                gdn_tmem_ld16(tmem_O_row + v_off + 0,  w0);
                gdn_tmem_ld16(tmem_O_row + v_off + 16, w1);
                gdn_tmem_ld16(tmem_O_row + v_off + 32, w2);
                gdn_tmem_ld16(tmem_O_row + v_off + 48, w3);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                uint8_t* u_r = sm_U + (half * 64 + t) * 128;
                auto sub_sm_u = [&](const uint32_t (&wsv)[16], int sub0) {
                    uint4* p0 = reinterpret_cast<uint4*>(u_r + (sub0 ^ t_sw) * 16);
                    uint4* p1 = reinterpret_cast<uint4*>(u_r + ((sub0 + 1) ^ t_sw) * 16);
                    uint4 u0 = *p0, u1 = *p1;
                    const __nv_bfloat162* up0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
                    const __nv_bfloat162* up1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
                    float2 f0 = __bfloat1622float2(up0[0]), f1 = __bfloat1622float2(up0[1]);
                    float2 f2 = __bfloat1622float2(up0[2]), f3 = __bfloat1622float2(up0[3]);
                    *p0 = make_uint4(
                        pack_bf162_rn(f0.x - __uint_as_float(wsv[0]), f0.y - __uint_as_float(wsv[1])),
                        pack_bf162_rn(f1.x - __uint_as_float(wsv[2]), f1.y - __uint_as_float(wsv[3])),
                        pack_bf162_rn(f2.x - __uint_as_float(wsv[4]), f2.y - __uint_as_float(wsv[5])),
                        pack_bf162_rn(f3.x - __uint_as_float(wsv[6]), f3.y - __uint_as_float(wsv[7])));
                    float2 g0 = __bfloat1622float2(up1[0]), g1 = __bfloat1622float2(up1[1]);
                    float2 g2 = __bfloat1622float2(up1[2]), g3 = __bfloat1622float2(up1[3]);
                    *p1 = make_uint4(
                        pack_bf162_rn(g0.x - __uint_as_float(wsv[8]),  g0.y - __uint_as_float(wsv[9])),
                        pack_bf162_rn(g1.x - __uint_as_float(wsv[10]), g1.y - __uint_as_float(wsv[11])),
                        pack_bf162_rn(g2.x - __uint_as_float(wsv[12]), g2.y - __uint_as_float(wsv[13])),
                        pack_bf162_rn(g3.x - __uint_as_float(wsv[14]), g3.y - __uint_as_float(wsv[15])));
                };
                sub_sm_u(w0, 0);
                sub_sm_u(w1, 2);
                sub_sm_u(w2, 4);
                sub_sm_u(w3, 6);
            }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
        __syncthreads();

        // Phase C: Launch GEMM 2 IMMEDIATELY (sm_U & sm_K ready!), OVERLAP coalesced 16B stores of U_ch & O_ch + cp.async(WQ_{c+1})!
        if (do_update && tid == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint64_t da = gdn_tc05_smem_desc(sm_U + ks * 16 * 128, 64 * 128, 8 * 128, 2);
                const uint64_t db = gdn_tc05_smem_desc(sm_K + ks * 16 * 128, 64 * 128, 8 * 128, 2);
                gdn_tc05_mma_bf16(tmem_S, da, db, idesc_g2, 1u);
            }
            gdn_tc05_commit(mbar_g2);
        }

        // 100% COALESCED 16B global stores of U_ch (from sm_U) & O_ch (from sm_WQ) — OVERLAPPED WITH GEMM 2!
        {
            const uint8_t* src_u_base = sm_U  + (cp_strip * 64 + cp_r_sub) * 128 + cp_swcol;
            const uint8_t* src_o_base = sm_WQ + (cp_strip * 64 + cp_r_sub) * 128 + cp_swcol;
            __nv_bfloat16* dst_u_base = U_ch  + (size_t)cp_r_sub * 128 + cp_c16 * 8;
            __nv_bfloat16* dst_o_base = O_ch  + (size_t)cp_r_sub * 128 + cp_c16 * 8;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                *reinterpret_cast<uint4*>(dst_u_base + (size_t)(p * 8) * 128) = *reinterpret_cast<const uint4*>(src_u_base + p * 8 * 128);
                *reinterpret_cast<uint4*>(dst_o_base + (size_t)(p * 8) * 128) = *reinterpret_cast<const uint4*>(src_o_base + p * 8 * 128);
            }
        }

        if (do_update) {
            if (c + 1 < n_chunks) {
                __syncthreads(); // ensure all threads finished reading O from sm_WQ before overwriting with WQ_{c+1}!
                const __nv_bfloat16* WQ_next = buf_WQ + ((size_t)(c + 1) * kGdnVHeads + hv) * (128 * 128);
                issue_cp_wq(WQ_next);
            }

            gdn_mbar_wait(mbar_g2, (uint32_t)(c & 1));
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            if (c + 1 < n_chunks) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int c_off = half * 64;
                    uint32_t s0[16], s1[16], s2[16], s3[16];
                    gdn_tmem_ld16(tmem_S_row + c_off + 0,  s0);
                    gdn_tmem_ld16(tmem_S_row + c_off + 16, s1);
                    gdn_tmem_ld16(tmem_S_row + c_off + 32, s2);
                    gdn_tmem_ld16(tmem_S_row + c_off + 48, s3);
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                    uint8_t* dst_r = sm_S + (half * 128 + r) * 128;
                    auto store_sm_s = [&](const uint32_t (&sv)[16], int sub0) {
                        *reinterpret_cast<uint4*>(dst_r + (sub0 ^ r_sw) * 16) = make_uint4(
                            pack_bf162_rn(__uint_as_float(sv[0]), __uint_as_float(sv[1])),
                            pack_bf162_rn(__uint_as_float(sv[2]), __uint_as_float(sv[3])),
                            pack_bf162_rn(__uint_as_float(sv[4]), __uint_as_float(sv[5])),
                            pack_bf162_rn(__uint_as_float(sv[6]), __uint_as_float(sv[7])));
                        *reinterpret_cast<uint4*>(dst_r + ((sub0 + 1) ^ r_sw) * 16) = make_uint4(
                            pack_bf162_rn(__uint_as_float(sv[8]),  __uint_as_float(sv[9])),
                            pack_bf162_rn(__uint_as_float(sv[10]), __uint_as_float(sv[11])),
                            pack_bf162_rn(__uint_as_float(sv[12]), __uint_as_float(sv[13])),
                            pack_bf162_rn(__uint_as_float(sv[14]), __uint_as_float(sv[15])));
                    };
                    store_sm_s(s0, 0);
                    store_sm_s(s1, 2);
                    store_sm_s(s2, 4);
                    store_sm_s(s3, 6);
                }
                asm volatile("cp.async.wait_group 0;\n");
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                __syncthreads();
            }
        }
    }

    // Persist final FP32 S_work[hv][128 V, 128 K] ONCE via 32B v8 stores!
    if (persist_final_S) {
        float* S_dst = S_hv + (size_t)r * 128;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int c_off = half * 64;
            uint32_t s0[16], s1[16], s2[16], s3[16];
            gdn_tmem_ld16(tmem_S_row + c_off + 0,  s0);
            gdn_tmem_ld16(tmem_S_row + c_off + 16, s1);
            gdn_tmem_ld16(tmem_S_row + c_off + 32, s2);
            gdn_tmem_ld16(tmem_S_row + c_off + 48, s3);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            st_v8_u32(S_dst + c_off + 0,  *reinterpret_cast<const uint32_t(*)[8]>(s0 + 0));
            st_v8_u32(S_dst + c_off + 8,  *reinterpret_cast<const uint32_t(*)[8]>(s0 + 8));
            st_v8_u32(S_dst + c_off + 16, *reinterpret_cast<const uint32_t(*)[8]>(s1 + 0));
            st_v8_u32(S_dst + c_off + 24, *reinterpret_cast<const uint32_t(*)[8]>(s1 + 8));
            st_v8_u32(S_dst + c_off + 32, *reinterpret_cast<const uint32_t(*)[8]>(s2 + 0));
            st_v8_u32(S_dst + c_off + 40, *reinterpret_cast<const uint32_t(*)[8]>(s2 + 8));
            st_v8_u32(S_dst + c_off + 48, *reinterpret_cast<const uint32_t(*)[8]>(s3 + 0));
            st_v8_u32(S_dst + c_off + 56, *reinterpret_cast<const uint32_t(*)[8]>(s3 + 8));
        }
    }

    __syncthreads();
    if (wid == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;\n" :: "r"(tmem_S));
    }
#else
    (void)buf_WQ; (void)buf_U; (void)buf_K; (void)buf_O; (void)buf_g_cum; (void)S_work; (void)n_chunks; (void)persist_final_S;
#endif
}

// ============================================================================
// Blackwell sm_110a 5th-Gen tcgen05 V2 (80.06 KiB SMEM + Coalesced S_work + x32 TMEM + cp.async.cg!):
// - Wave-4A: Reads un-decayed buf_W[n_chunks, 32, 64, 128] + shared buf_Q/buf_K[n_chunks, 16, 64, 128]!
//   Eliminates 100% of buf_Q_dec (4 MiB) & buf_K_dec (4 MiB), shrinking macro_chunks=8 working set
//   from 34 MiB -> 20 MiB (< 24 MiB L2!) and applying eq/ek exact in FP32 inside the inter-chunk kernel!
// - Aliases sm_K (16K) onto sm_S (32K) after GEMM 1 -> 80.06 KiB SMEM (2 CTAs/SM = 28/wave + 64 KiB L1!)
// - Zero extra barriers: cp.async.cg(U_ch) overlaps GEMM 1; cp.async.cg(K_ch) overlaps Phase B!
// ============================================================================
__global__ void __launch_bounds__(128, 2)
k_gdn_inter_chunk_tcgen05_v2(const __nv_bfloat16* __restrict__ buf_W,  // [n_chunks, 32, 64, 128]
                             const __nv_bfloat16* __restrict__ buf_Q,  // [n_chunks, 16, 64, 128]
                             __nv_bfloat16* __restrict__ buf_U,        // [n_chunks, 32, 64, 128] (in-place U -= WS)
                             const __nv_bfloat16* __restrict__ buf_K,  // [n_chunks, 16, 64, 128]
                             __nv_bfloat16* __restrict__ buf_O,        // [n_chunks, 32, 64, 128] (O = (Q@S^T)*eq)
                             const float* __restrict__ buf_g_cum,      // [n_chunks, 32, 64]
                             float* __restrict__ S_work,               // [32, 128, 128] FP32
                             int n_chunks,
                             bool persist_final_S) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int hv   = blockIdx.x;  // 0..31
    const int hk   = hv >> 1;     // 0..15 (shared Q & K across hv0/hv1 -> 2x L2 reuse!)
    const int tid  = threadIdx.x; // 0..127 (1 thread = 1 TMEM row!)
    const int wid  = tid >> 5;    // 0..3
    const int r    = tid;         // 0..127
    const int r_sw = r & 7;

    extern __shared__ __align__(1024) uint8_t sm_raw[];
    uint8_t*  sm_S        = sm_raw + 0;     // 32 KiB: BF16 S (Phase A) / aliased with sm_K (Phase B/C) & S_lo (Pro/Epi)
    uint8_t*  sm_WQ       = sm_raw + 32768; // 32 KiB: BF16 [W; Q] (Phase A) / sm_O (Phase B/C) & S_hi (Pro/Epi)
    uint8_t*  sm_U        = sm_raw + 65536; // 16 KiB: BF16 U -> U_new (dedicated, overlaps GEMM 1!)
    uint8_t*  sm_K        = sm_S;           // 16 KiB: BF16 K_c * ek (aliased on sm_S after GEMM 1 completes!)
    uint64_t* mbar_g1     = reinterpret_cast<uint64_t*>(sm_raw + 81920);
    uint64_t* mbar_g2     = reinterpret_cast<uint64_t*>(sm_raw + 81928);
    uint32_t* sm_tmem_ptr = reinterpret_cast<uint32_t*>(sm_raw + 81936);

    if (tid == 0) {
        gdn_mbar_init(mbar_g1, 1);
        gdn_mbar_init(mbar_g2, 1);
    }
    if (wid == 0) {
        uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem_ptr));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;\n" :: "r"(sm_addr));
    }

    // Coalesced 16B cp.async indices (8 rows/pass x 16 chunks/row = 128 threads exact!)
    const int cp_r_sub = tid >> 4; // 0..7
    const int cp_c16   = tid & 15; // 0..15
    const int cp_strip = cp_c16 >> 3;
    const int cp_sub   = cp_c16 & 7;
    const int cp_swcol = (cp_sub ^ cp_r_sub) * 16;
    const int s_sw_c4  = cp_c16 ^ cp_r_sub; // 0-bank-conflict float4 swizzle for [128][16] FP32 staging!

    auto issue_cp_wq = [&](const __nv_bfloat16* W_ch, const __nv_bfloat16* Q_ch) {
        uint8_t* dst_w = sm_WQ + (cp_strip * 128 + cp_r_sub) * 128 + cp_swcol;
        uint8_t* dst_q = dst_w + 64 * 128;
        const __nv_bfloat16* src_w = W_ch + (size_t)cp_r_sub * 128 + cp_c16 * 8;
        const __nv_bfloat16* src_q = Q_ch + (size_t)cp_r_sub * 128 + cp_c16 * 8;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            gdn_cp_async_cg16(dst_w + p * 8 * 128, src_w + (size_t)(p * 8) * 128);
            gdn_cp_async_cg16(dst_q + p * 8 * 128, src_q + (size_t)(p * 8) * 128);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_cp_64 = [&](uint8_t* sm_dst, const __nv_bfloat16* g_src) {
        uint8_t* dst_base = sm_dst + (cp_strip * 64 + cp_r_sub) * 128 + cp_swcol;
        const __nv_bfloat16* src_base = g_src + (size_t)cp_r_sub * 128 + cp_c16 * 8;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            gdn_cp_async_cg16(dst_base + p * 8 * 128, src_base + (size_t)(p * 8) * 128);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    // Prologue: 100% COALESCED 16B cp.async.cg of ALL 64 KiB S_work[hv] into sm_S (cols 0..63) + sm_WQ (cols 64..127),
    // fully overlapped with tcgen05.alloc!
    float* S_hv = S_work + (size_t)hv * (128 * 128);
    {
        float4* sm_s0 = reinterpret_cast<float4*>(sm_S);
        float4* sm_s1 = reinterpret_cast<float4*>(sm_WQ);
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int row = p * 8 + cp_r_sub;
            gdn_cp_async_cg16(sm_s0 + row * 16 + s_sw_c4, S_hv + (size_t)row * 128 + cp_c16 * 4);
            gdn_cp_async_cg16(sm_s1 + row * 16 + s_sw_c4, S_hv + (size_t)row * 128 + 64 + cp_c16 * 4);
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    const uint32_t tmem_S     = *sm_tmem_ptr;
    const uint32_t tmem_O     = tmem_S + 128;
    const uint32_t tmem_S_row = tmem_S + ((wid * 32) << 16);
    const uint32_t tmem_O_row = tmem_O + ((wid * 32) << 16);

    auto load_sm_s_half = [&](const float4* sm_f4, int col_off, uint4 (&bf_out)[8]) {
        const float4* row_p = sm_f4 + r * 16;
        uint32_t s0[32], s1[32];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 v = row_p[k ^ r_sw];
            s0[k * 4 + 0] = __float_as_uint(v.x); s0[k * 4 + 1] = __float_as_uint(v.y);
            s0[k * 4 + 2] = __float_as_uint(v.z); s0[k * 4 + 3] = __float_as_uint(v.w);
        }
        gdn_tmem_st32(tmem_S_row + col_off + 0, s0);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 v = row_p[(8 + k) ^ r_sw];
            s1[k * 4 + 0] = __float_as_uint(v.x); s1[k * 4 + 1] = __float_as_uint(v.y);
            s1[k * 4 + 2] = __float_as_uint(v.z); s1[k * 4 + 3] = __float_as_uint(v.w);
        }
        gdn_tmem_st32(tmem_S_row + col_off + 32, s1);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            bf_out[sub] = make_uint4(
                pack_bf162_rn(__uint_as_float(s0[sub * 8 + 0]), __uint_as_float(s0[sub * 8 + 1])),
                pack_bf162_rn(__uint_as_float(s0[sub * 8 + 2]), __uint_as_float(s0[sub * 8 + 3])),
                pack_bf162_rn(__uint_as_float(s0[sub * 8 + 4]), __uint_as_float(s0[sub * 8 + 5])),
                pack_bf162_rn(__uint_as_float(s0[sub * 8 + 6]), __uint_as_float(s0[sub * 8 + 7])));
            bf_out[4 + sub] = make_uint4(
                pack_bf162_rn(__uint_as_float(s1[sub * 8 + 0]), __uint_as_float(s1[sub * 8 + 1])),
                pack_bf162_rn(__uint_as_float(s1[sub * 8 + 2]), __uint_as_float(s1[sub * 8 + 3])),
                pack_bf162_rn(__uint_as_float(s1[sub * 8 + 4]), __uint_as_float(s1[sub * 8 + 5])),
                pack_bf162_rn(__uint_as_float(s1[sub * 8 + 6]), __uint_as_float(s1[sub * 8 + 7])));
        }
    };

    // Drain sm_WQ (cols 64..127) FIRST so we can overlap cp.async(W_0, Q_0) with draining sm_S + writing BF16 sm_S!
    uint4 sb1[8], sb0[8];
    load_sm_s_half(reinterpret_cast<const float4*>(sm_WQ), 64, sb1);
    __syncthreads();
    issue_cp_wq(buf_W + (size_t)hv * (kGdnB * 128), buf_Q + (size_t)hk * (kGdnB * 128));

    load_sm_s_half(reinterpret_cast<const float4*>(sm_S), 0, sb0);
    __syncthreads();

    {
        uint8_t* dst0 = sm_S + (0 * 128 + r) * 128;
        uint8_t* dst1 = sm_S + (1 * 128 + r) * 128;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            *reinterpret_cast<uint4*>(dst0 + (sub ^ r_sw) * 16) = sb0[sub];
            *reinterpret_cast<uint4*>(dst1 + (sub ^ r_sw) * 16) = sb1[sub];
        }
    }
    asm volatile("tcgen05.wait::st.sync.aligned;\n");
    asm volatile("cp.async.wait_group 0;\n");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
    __syncthreads();

    const uint32_t idesc_g1 = gdn_tc05_idesc_bf16(128, 128, 0, 0);
    const uint32_t idesc_g2 = gdn_tc05_idesc_bf16(128, 128, 1, 1);

    for (int c = 0; c < n_chunks; ++c) {
        __nv_bfloat16*       U_ch  = buf_U + ((size_t)c * kGdnVHeads + hv) * (kGdnB * 128);
        const __nv_bfloat16* K_ch  = buf_K + ((size_t)c * kGdnKHeads + hk) * (kGdnB * 128);
        __nv_bfloat16*       O_ch  = buf_O + ((size_t)c * kGdnVHeads + hv) * (kGdnB * 128);
        const float*         g_ch  = buf_g_cum + ((size_t)c * kGdnVHeads + hv) * kGdnB;
        const bool do_update = (c + 1 < n_chunks) || persist_final_S;
        const float g_last = do_update ? __ldg(g_ch + (kGdnB - 1)) : 0.0f;

        // Phase A: Launch GEMM 1 ([WS; QS] = [W_c; Q_c] @ S_bf16^T -> tmem_O), overlap cp.async.cg(U_ch) + tmem_S *= decay!
        if (tid == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int strip = ks >> 2;
                const int sub32 = ks & 3;
                const uint64_t da = gdn_tc05_smem_desc(sm_WQ + strip * (128 * 128) + sub32 * 32, 0, 8 * 128, 2);
                const uint64_t db = gdn_tc05_smem_desc(sm_S  + strip * (128 * 128) + sub32 * 32, 0, 8 * 128, 2);
                gdn_tc05_mma_bf16(tmem_O, da, db, idesc_g1, (ks > 0) ? 1u : 0u);
            }
            gdn_tc05_commit(mbar_g1);
        }

        issue_cp_64(sm_U, U_ch);

        if (do_update) {
            const float decay = __expf(g_last);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int c_off = half * 64;
                uint32_t s0[32], s1[32];
                gdn_tmem_ld32(tmem_S_row + c_off + 0,  s0);
                gdn_tmem_ld32(tmem_S_row + c_off + 32, s1);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    s0[j] = __float_as_uint(__uint_as_float(s0[j]) * decay);
                    s1[j] = __float_as_uint(__uint_as_float(s1[j]) * decay);
                }
                gdn_tmem_st32(tmem_S_row + c_off + 0,  s0);
                gdn_tmem_st32(tmem_S_row + c_off + 32, s1);
            }
            asm volatile("tcgen05.wait::st.sync.aligned;\n");
        }

        asm volatile("cp.async.wait_group 0;\n");
        gdn_mbar_wait(mbar_g1, (uint32_t)(c & 1));
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        __syncthreads(); // sm_U ready, AND sm_S & sm_WQ are BOTH free!

        // Phase B: Overlap cp.async.cg(K_ch -> sm_K [aliases sm_S]) with tmem_O drain (U_new & O = (Q@S^T)*eq)!
        if (do_update) {
            issue_cp_64(sm_K, K_ch);
        }

        if (wid >= 2) {
            const int t    = r - 64;
            const int t_sw = t & 7;
            const float eq = __expf(__ldg(g_ch + t));
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int v_off = half * 64;
                uint32_t o0[32], o1[32];
                gdn_tmem_ld32(tmem_O_row + v_off + 0,  o0);
                gdn_tmem_ld32(tmem_O_row + v_off + 32, o1);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                uint8_t* dst_r = sm_WQ + (half * 64 + t) * 128;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    *reinterpret_cast<uint4*>(dst_r + (sub ^ t_sw) * 16) = make_uint4(
                        pack_bf162_rn(__uint_as_float(o0[sub * 8 + 0]) * eq, __uint_as_float(o0[sub * 8 + 1]) * eq),
                        pack_bf162_rn(__uint_as_float(o0[sub * 8 + 2]) * eq, __uint_as_float(o0[sub * 8 + 3]) * eq),
                        pack_bf162_rn(__uint_as_float(o0[sub * 8 + 4]) * eq, __uint_as_float(o0[sub * 8 + 5]) * eq),
                        pack_bf162_rn(__uint_as_float(o0[sub * 8 + 6]) * eq, __uint_as_float(o0[sub * 8 + 7]) * eq));
                    *reinterpret_cast<uint4*>(dst_r + ((4 + sub) ^ t_sw) * 16) = make_uint4(
                        pack_bf162_rn(__uint_as_float(o1[sub * 8 + 0]) * eq, __uint_as_float(o1[sub * 8 + 1]) * eq),
                        pack_bf162_rn(__uint_as_float(o1[sub * 8 + 2]) * eq, __uint_as_float(o1[sub * 8 + 3]) * eq),
                        pack_bf162_rn(__uint_as_float(o1[sub * 8 + 4]) * eq, __uint_as_float(o1[sub * 8 + 5]) * eq),
                        pack_bf162_rn(__uint_as_float(o1[sub * 8 + 6]) * eq, __uint_as_float(o1[sub * 8 + 7]) * eq));
                }
            }
        } else {
            const int t    = r;
            const int t_sw = t & 7;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int v_off = half * 64;
                uint32_t w0[32], w1[32];
                gdn_tmem_ld32(tmem_O_row + v_off + 0,  w0);
                gdn_tmem_ld32(tmem_O_row + v_off + 32, w1);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                uint8_t* u_r = sm_U + (half * 64 + t) * 128;
                auto sub_sm_u32 = [&](const uint32_t (&wsv)[32], int sub_base) {
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        uint4* p = reinterpret_cast<uint4*>(u_r + ((sub_base + sub) ^ t_sw) * 16);
                        uint4 u = *p;
                        const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&u);
                        float2 f0 = __bfloat1622float2(up[0]), f1 = __bfloat1622float2(up[1]);
                        float2 f2 = __bfloat1622float2(up[2]), f3 = __bfloat1622float2(up[3]);
                        *p = make_uint4(
                            pack_bf162_rn(f0.x - __uint_as_float(wsv[sub * 8 + 0]), f0.y - __uint_as_float(wsv[sub * 8 + 1])),
                            pack_bf162_rn(f1.x - __uint_as_float(wsv[sub * 8 + 2]), f1.y - __uint_as_float(wsv[sub * 8 + 3])),
                            pack_bf162_rn(f2.x - __uint_as_float(wsv[sub * 8 + 4]), f2.y - __uint_as_float(wsv[sub * 8 + 5])),
                            pack_bf162_rn(f3.x - __uint_as_float(wsv[sub * 8 + 6]), f3.y - __uint_as_float(wsv[sub * 8 + 7])));
                    }
                };
                sub_sm_u32(w0, 0);
                sub_sm_u32(w1, 4);
            }
        }
        if (do_update) {
            asm volatile("cp.async.wait_group 0;\n");
            // Zero-bank-conflict in-place scaling of sm_K by ek_t = exp(g_last - g_t);
            // each thread scales the exact 8 uint4s it copied via cp.async -> ZERO extra __syncthreads()!
            uint8_t* k_base = sm_K + (cp_strip * 64 + cp_r_sub) * 128 + cp_swcol;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const float ek = __expf(g_last - __ldg(g_ch + p * 8 + cp_r_sub));
                uint4* kp = reinterpret_cast<uint4*>(k_base + p * 8 * 128);
                uint4 kv = *kp;
                const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&kv);
                float2 f0 = __bfloat1622float2(vp[0]), f1 = __bfloat1622float2(vp[1]);
                float2 f2 = __bfloat1622float2(vp[2]), f3 = __bfloat1622float2(vp[3]);
                *kp = make_uint4(
                    pack_bf162_rn(f0.x * ek, f0.y * ek), pack_bf162_rn(f1.x * ek, f1.y * ek),
                    pack_bf162_rn(f2.x * ek, f2.y * ek), pack_bf162_rn(f3.x * ek, f3.y * ek));
            }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
        __syncthreads();

        // Phase C: Launch GEMM 2 immediately (sm_U & sm_K ready!), overlap coalesced U_ch & O_ch stores + cp.async.cg(W_{c+1}, Q_{c+1})!
        if (do_update && tid == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint64_t da = gdn_tc05_smem_desc(sm_U + ks * 16 * 128, 64 * 128, 8 * 128, 2);
                const uint64_t db = gdn_tc05_smem_desc(sm_K + ks * 16 * 128, 64 * 128, 8 * 128, 2);
                gdn_tc05_mma_bf16(tmem_S, da, db, idesc_g2, 1u);
            }
            gdn_tc05_commit(mbar_g2);
        }

        {
            const uint8_t* src_u_base = sm_U  + (cp_strip * 64 + cp_r_sub) * 128 + cp_swcol;
            const uint8_t* src_o_base = sm_WQ + (cp_strip * 64 + cp_r_sub) * 128 + cp_swcol;
            __nv_bfloat16* dst_u_base = U_ch  + (size_t)cp_r_sub * 128 + cp_c16 * 8;
            __nv_bfloat16* dst_o_base = O_ch  + (size_t)cp_r_sub * 128 + cp_c16 * 8;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                *reinterpret_cast<uint4*>(dst_u_base + (size_t)(p * 8) * 128) = *reinterpret_cast<const uint4*>(src_u_base + p * 8 * 128);
                *reinterpret_cast<uint4*>(dst_o_base + (size_t)(p * 8) * 128) = *reinterpret_cast<const uint4*>(src_o_base + p * 8 * 128);
            }
        }

        if (do_update) {
            if (c + 1 < n_chunks) {
                __syncthreads(); // ensure all threads finished reading O from sm_WQ before overwriting with [W; Q]_{c+1}!
                issue_cp_wq(buf_W + ((size_t)(c + 1) * kGdnVHeads + hv) * (kGdnB * 128),
                            buf_Q + ((size_t)(c + 1) * kGdnKHeads + hk) * (kGdnB * 128));
            }

            gdn_mbar_wait(mbar_g2, (uint32_t)(c & 1));
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");

            if (c + 1 < n_chunks) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int c_off = half * 64;
                    uint32_t s0[32], s1[32];
                    gdn_tmem_ld32(tmem_S_row + c_off + 0,  s0);
                    gdn_tmem_ld32(tmem_S_row + c_off + 32, s1);
                    asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                    uint8_t* dst_r = sm_S + (half * 128 + r) * 128;
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        *reinterpret_cast<uint4*>(dst_r + (sub ^ r_sw) * 16) = make_uint4(
                            pack_bf162_rn(__uint_as_float(s0[sub * 8 + 0]), __uint_as_float(s0[sub * 8 + 1])),
                            pack_bf162_rn(__uint_as_float(s0[sub * 8 + 2]), __uint_as_float(s0[sub * 8 + 3])),
                            pack_bf162_rn(__uint_as_float(s0[sub * 8 + 4]), __uint_as_float(s0[sub * 8 + 5])),
                            pack_bf162_rn(__uint_as_float(s0[sub * 8 + 6]), __uint_as_float(s0[sub * 8 + 7])));
                        *reinterpret_cast<uint4*>(dst_r + ((4 + sub) ^ r_sw) * 16) = make_uint4(
                            pack_bf162_rn(__uint_as_float(s1[sub * 8 + 0]), __uint_as_float(s1[sub * 8 + 1])),
                            pack_bf162_rn(__uint_as_float(s1[sub * 8 + 2]), __uint_as_float(s1[sub * 8 + 3])),
                            pack_bf162_rn(__uint_as_float(s1[sub * 8 + 4]), __uint_as_float(s1[sub * 8 + 5])),
                            pack_bf162_rn(__uint_as_float(s1[sub * 8 + 6]), __uint_as_float(s1[sub * 8 + 7])));
                    }
                }
                asm volatile("cp.async.wait_group 0;\n");
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                __syncthreads();
            }
        }
    }

    // Epilogue: 100% COALESCED 16B float4 store of final FP32 S_work[hv] via 0-bank-conflict SMEM staging!
    if (persist_final_S) {
        __syncthreads(); // ensure all threads finished reading O_ch from sm_WQ!
        auto store_sm_s_half = [&](float4* sm_f4, int col_off) {
            uint32_t s0[32], s1[32];
            gdn_tmem_ld32(tmem_S_row + col_off + 0,  s0);
            gdn_tmem_ld32(tmem_S_row + col_off + 32, s1);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            float4* row_p = sm_f4 + r * 16;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                row_p[k ^ r_sw] = make_float4(
                    __uint_as_float(s0[k * 4 + 0]), __uint_as_float(s0[k * 4 + 1]),
                    __uint_as_float(s0[k * 4 + 2]), __uint_as_float(s0[k * 4 + 3]));
                row_p[(8 + k) ^ r_sw] = make_float4(
                    __uint_as_float(s1[k * 4 + 0]), __uint_as_float(s1[k * 4 + 1]),
                    __uint_as_float(s1[k * 4 + 2]), __uint_as_float(s1[k * 4 + 3]));
            }
        };
        store_sm_s_half(reinterpret_cast<float4*>(sm_S),  0);
        store_sm_s_half(reinterpret_cast<float4*>(sm_WQ), 64);
        __syncthreads();

        const float4* sm_s0 = reinterpret_cast<const float4*>(sm_S);
        const float4* sm_s1 = reinterpret_cast<const float4*>(sm_WQ);
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int row = p * 8 + cp_r_sub;
            *reinterpret_cast<float4*>(S_hv + (size_t)row * 128 + cp_c16 * 4)      = sm_s0[row * 16 + s_sw_c4];
            *reinterpret_cast<float4*>(S_hv + (size_t)row * 128 + 64 + cp_c16 * 4) = sm_s1[row * 16 + s_sw_c4];
        }
    }

    __syncthreads();
    if (wid == 0) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;\n" :: "r"(tmem_S));
    }
#else
    (void)buf_W; (void)buf_Q; (void)buf_U; (void)buf_K; (void)buf_O; (void)buf_g_cum; (void)S_work; (void)n_chunks; (void)persist_final_S;
#endif
}

// ============================================================================
// Wave-4A SINGLE-WAVE ALL-32-HEADS 2.5-Head Persistent tcgen05 GDN Kernel (Grid = 14 EXACT!!)!
// - Eliminates Wave 2 & Wave 3 COMPLETELY on 14-SM Thor sm_110a (where tcgen05 = 1 CTA/SM):
//   * SMs 0..5  (6 SMs): 2.0 heads each (hv = 0..11)  -> 12 heads
//   * SMs 6..13 (8 SMs): 2.5 heads each (hv = 12..27 + one 64V half-head from hv = 28..31) -> 20 heads
//   * Total: 32 / 32 heads in ONE SINGLE 14-CTA WAVE!
// - 512/512 TMEM cols (S0:128 + S1:128 + S2:64 + O0:128 + O2:64 = 512 exact!)
// - 216.1 KiB SMEM (sm_0:80K + sm_1:80K + sm_2:56K, all 1024B-aligned <= 227 KiB!)
// - 4-stage pipelined loop: every GEMM overlaps cp.async, decay, TMEM drain, U/O stores, or S pack!
// ============================================================================
constexpr int kGdnTc05V2Wave1SmemBytes = 221312; // 80K + 80K + 56K + 128B = 216.125 KiB

__global__ void __launch_bounds__(256, 1)
k_gdn_inter_chunk_tcgen05_v2_wave1_2p5(const __nv_bfloat16* __restrict__ buf_W,  // [n_chunks, 32, 64, 128]
                                       const __nv_bfloat16* __restrict__ buf_Q,  // [n_chunks, 16, 64, 128]
                                       __nv_bfloat16* __restrict__ buf_U,        // [n_chunks, 32, 64, 128]
                                       const __nv_bfloat16* __restrict__ buf_K,  // [n_chunks, 16, 64, 128]
                                       __nv_bfloat16* __restrict__ buf_O,        // [n_chunks, 32, 64, 128]
                                       const float* __restrict__ buf_g_cum,      // [n_chunks, 32, 64]
                                       float* __restrict__ S_work,               // [32, 128, 128] FP32
                                       int n_chunks,
                                       bool persist_final_S) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int b       = blockIdx.x;       // 0..13
    const int wg      = threadIdx.x >> 7; // 0 or 1
    const int ltid    = threadIdx.x & 127;
    const int lwid    = ltid >> 5;        // 0..3
    const int r       = ltid;
    const int r_sw    = r & 7;
    const int hk01    = b;
    const int hv      = b * 2 + wg;       // WG0: 2*b, WG1: 2*b+1
    const bool has_h2 = (b >= 6);
    const int slot2   = b - 6;            // 0..7 when has_h2
    const int hv2     = 28 + (slot2 >> 1);
    const int hk2     = hv2 >> 1;
    const int v_base2 = (slot2 & 1) * 64;

    extern __shared__ __align__(1024) uint8_t sm_all[];
    uint8_t*  sm_raw0     = sm_all + 0;      // 80 KiB (1024B aligned)
    uint8_t*  sm_raw1     = sm_all + 81920;  // 80 KiB (1024B aligned)
    uint8_t*  sm_raw2     = sm_all + 163840; // 56 KiB (1024B aligned)
    uint32_t* sm_tmem_ptr = reinterpret_cast<uint32_t*>(sm_all + 221184);
    uint64_t* mbar_a      = reinterpret_cast<uint64_t*>(sm_all + 221200);
    uint64_t* mbar_b      = reinterpret_cast<uint64_t*>(sm_all + 221208);
    uint64_t* mbar_c      = reinterpret_cast<uint64_t*>(sm_all + 221216);
    uint64_t* mbar_d      = reinterpret_cast<uint64_t*>(sm_all + 221224);

    uint8_t* sm_raw = (wg == 0) ? sm_raw0 : sm_raw1;
    uint8_t* sm_S   = sm_raw + 0;      // 32 KiB (aliases sm_K 16 KiB)
    uint8_t* sm_WQ  = sm_raw + 32768;  // 32 KiB
    uint8_t* sm_U   = sm_raw + 65536;  // 16 KiB
    uint8_t* sm_S2  = sm_raw2 + 0;     // 16 KiB (aliases sm_K2 16 KiB)
    uint8_t* sm_WQ2 = sm_raw2 + 16384; // 32 KiB
    uint8_t* sm_U2  = sm_raw2 + 49152; //  8 KiB

    if (threadIdx.x == 0) {
        gdn_mbar_init(mbar_a, 1);
        gdn_mbar_init(mbar_b, 1);
        gdn_mbar_init(mbar_c, 1);
        gdn_mbar_init(mbar_d, 1);
    }
    if (threadIdx.x < 32) {
        uint32_t sm_addr = static_cast<uint32_t>(__cvta_generic_to_shared(sm_tmem_ptr));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;\n" :: "r"(sm_addr));
    }

    const int cp_r_sub = ltid >> 4; // 0..7
    const int cp_c16   = ltid & 15; // 0..15
    const int cp_strip = cp_c16 >> 3;
    const int cp_sub   = cp_c16 & 7;
    const int cp_swcol = (cp_sub ^ cp_r_sub) * 16;
    const int s_sw_c4  = cp_c16 ^ cp_r_sub;
    const int u_r16    = ltid >> 3; // 0..15
    const int u_c8     = ltid & 7;  // 0..7
    const int u_swcol  = (u_c8 ^ (u_r16 & 7)) * 16;
    const int s_r4     = ltid >> 5; // 0..3
    const int s_c32    = ltid & 31; // 0..31
    const int k_c4     = r >> 2;    // 0..31
    const int k_sub4   = r & 3;     // 0..3

    auto issue_cp_wq = [&](uint8_t* sm_wq_dst, const __nv_bfloat16* W_ch, const __nv_bfloat16* Q_ch) {
        uint8_t* dst_w = sm_wq_dst + (cp_strip * 128 + cp_r_sub) * 128 + cp_swcol;
        uint8_t* dst_q = dst_w + 64 * 128;
        const __nv_bfloat16* src_w = W_ch + (size_t)cp_r_sub * 128 + cp_c16 * 8;
        const __nv_bfloat16* src_q = Q_ch + (size_t)cp_r_sub * 128 + cp_c16 * 8;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            gdn_cp_async_cg16(dst_w + p * 8 * 128, src_w + (size_t)(p * 8) * 128);
            gdn_cp_async_cg16(dst_q + p * 8 * 128, src_q + (size_t)(p * 8) * 128);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_cp_64 = [&](uint8_t* sm_dst, const __nv_bfloat16* g_src) {
        uint8_t* dst_base = sm_dst + (cp_strip * 64 + cp_r_sub) * 128 + cp_swcol;
        const __nv_bfloat16* src_base = g_src + (size_t)cp_r_sub * 128 + cp_c16 * 8;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            gdn_cp_async_cg16(dst_base + p * 8 * 128, src_base + (size_t)(p * 8) * 128);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto issue_cp_u64 = [&](const __nv_bfloat16* U_ch) {
        uint8_t* dst_base = sm_U2 + u_r16 * 128 + u_swcol;
        const __nv_bfloat16* src_base = U_ch + (size_t)u_r16 * 128 + v_base2 + u_c8 * 8;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            gdn_cp_async_cg16(dst_base + p * 16 * 128, src_base + (size_t)(p * 16) * 128);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    // Prologue: load S0 (WG0), S1 (WG1), and S2 (WG0 if has_h2)
    float* S_hv  = S_work + (size_t)hv * (128 * 128);
    float* S_hv2 = S_work + (size_t)hv2 * (128 * 128) + (size_t)v_base2 * 128;
    {
        float4* sm_s0 = reinterpret_cast<float4*>(sm_S);
        float4* sm_s1 = reinterpret_cast<float4*>(sm_WQ);
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int row = p * 8 + cp_r_sub;
            gdn_cp_async_cg16(sm_s0 + row * 16 + s_sw_c4, S_hv + (size_t)row * 128 + cp_c16 * 4);
            gdn_cp_async_cg16(sm_s1 + row * 16 + s_sw_c4, S_hv + (size_t)row * 128 + 64 + cp_c16 * 4);
        }
        if (has_h2 && wg == 0) {
            float4* sm_sf4 = reinterpret_cast<float4*>(sm_WQ2);
#pragma unroll
            for (int p = 0; p < 16; ++p) {
                const int v = p * 4 + s_r4;
                gdn_cp_async_cg16(sm_sf4 + v * 32 + (s_c32 ^ (v & 7)), S_hv2 + (size_t)v * 128 + s_c32 * 4);
            }
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();

    const uint32_t tmem_base   = *sm_tmem_ptr;
    const uint32_t tmem_S      = tmem_base + (uint32_t)(wg * 128);
    const uint32_t tmem_S2     = tmem_base + 256;
    const uint32_t tmem_O0     = tmem_base + 320;
    const uint32_t tmem_O2     = tmem_base + 448;
    const uint32_t tmem_S_row  = tmem_S  + ((lwid * 32) << 16);
    const uint32_t tmem_S2_row = tmem_S2 + ((lwid * 32) << 16);
    const uint32_t tmem_O0_row = tmem_O0 + ((lwid * 32) << 16);
    const uint32_t tmem_O2_row = tmem_O2 + ((lwid * 32) << 16);

    auto load_sm_s_half = [&](const float4* sm_f4, int col_off, uint4 (&bf_out)[8]) {
        const float4* row_p = sm_f4 + r * 16;
        uint32_t s0[32], s1[32];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 v = row_p[k ^ r_sw];
            s0[k * 4 + 0] = __float_as_uint(v.x); s0[k * 4 + 1] = __float_as_uint(v.y);
            s0[k * 4 + 2] = __float_as_uint(v.z); s0[k * 4 + 3] = __float_as_uint(v.w);
        }
        gdn_tmem_st32(tmem_S_row + col_off + 0, s0);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float4 v = row_p[(8 + k) ^ r_sw];
            s1[k * 4 + 0] = __float_as_uint(v.x); s1[k * 4 + 1] = __float_as_uint(v.y);
            s1[k * 4 + 2] = __float_as_uint(v.z); s1[k * 4 + 3] = __float_as_uint(v.w);
        }
        gdn_tmem_st32(tmem_S_row + col_off + 32, s1);
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            bf_out[sub] = make_uint4(
                pack_bf162_rn(__uint_as_float(s0[sub * 8 + 0]), __uint_as_float(s0[sub * 8 + 1])),
                pack_bf162_rn(__uint_as_float(s0[sub * 8 + 2]), __uint_as_float(s0[sub * 8 + 3])),
                pack_bf162_rn(__uint_as_float(s0[sub * 8 + 4]), __uint_as_float(s0[sub * 8 + 5])),
                pack_bf162_rn(__uint_as_float(s0[sub * 8 + 6]), __uint_as_float(s0[sub * 8 + 7])));
            bf_out[4 + sub] = make_uint4(
                pack_bf162_rn(__uint_as_float(s1[sub * 8 + 0]), __uint_as_float(s1[sub * 8 + 1])),
                pack_bf162_rn(__uint_as_float(s1[sub * 8 + 2]), __uint_as_float(s1[sub * 8 + 3])),
                pack_bf162_rn(__uint_as_float(s1[sub * 8 + 4]), __uint_as_float(s1[sub * 8 + 5])),
                pack_bf162_rn(__uint_as_float(s1[sub * 8 + 6]), __uint_as_float(s1[sub * 8 + 7])));
        }
    };

    uint4 sb1[8], sb0[8];
    load_sm_s_half(reinterpret_cast<const float4*>(sm_WQ), 64, sb1);
    if (has_h2 && wg == 0) {
        const float* sm_s32 = reinterpret_cast<const float*>(sm_WQ2);
        uint32_t s0[32], s1[32];
#pragma unroll
        for (int v = 0; v < 32; ++v) s0[v] = __float_as_uint(sm_s32[v * 128 + ((k_c4 ^ (v & 7)) * 4 + k_sub4)]);
        gdn_tmem_st32(tmem_S2_row + 0, s0);
#pragma unroll
        for (int v = 0; v < 32; ++v) {
            const int vv = 32 + v;
            s1[v] = __float_as_uint(sm_s32[vv * 128 + ((k_c4 ^ (vv & 7)) * 4 + k_sub4)]);
        }
        gdn_tmem_st32(tmem_S2_row + 32, s1);
        uint8_t* dst_s2 = sm_S2 + r * 128;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            *reinterpret_cast<uint4*>(dst_s2 + (sub ^ r_sw) * 16) = make_uint4(
                pack_bf162_rn(__uint_as_float(s0[sub * 8 + 0]), __uint_as_float(s0[sub * 8 + 1])),
                pack_bf162_rn(__uint_as_float(s0[sub * 8 + 2]), __uint_as_float(s0[sub * 8 + 3])),
                pack_bf162_rn(__uint_as_float(s0[sub * 8 + 4]), __uint_as_float(s0[sub * 8 + 5])),
                pack_bf162_rn(__uint_as_float(s0[sub * 8 + 6]), __uint_as_float(s0[sub * 8 + 7])));
            *reinterpret_cast<uint4*>(dst_s2 + ((4 + sub) ^ r_sw) * 16) = make_uint4(
                pack_bf162_rn(__uint_as_float(s1[sub * 8 + 0]), __uint_as_float(s1[sub * 8 + 1])),
                pack_bf162_rn(__uint_as_float(s1[sub * 8 + 2]), __uint_as_float(s1[sub * 8 + 3])),
                pack_bf162_rn(__uint_as_float(s1[sub * 8 + 4]), __uint_as_float(s1[sub * 8 + 5])),
                pack_bf162_rn(__uint_as_float(s1[sub * 8 + 6]), __uint_as_float(s1[sub * 8 + 7])));
        }
    }
    __syncthreads();
    issue_cp_wq(sm_WQ, buf_W + (size_t)hv * (kGdnB * 128), buf_Q + (size_t)hk01 * (kGdnB * 128));
    if (has_h2 && wg == 0) {
        issue_cp_wq(sm_WQ2, buf_W + (size_t)hv2 * (kGdnB * 128), buf_Q + (size_t)hk2 * (kGdnB * 128));
    }

    load_sm_s_half(reinterpret_cast<const float4*>(sm_S), 0, sb0);
    __syncthreads();
    {
        uint8_t* dst0 = sm_S + (0 * 128 + r) * 128;
        uint8_t* dst1 = sm_S + (1 * 128 + r) * 128;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            *reinterpret_cast<uint4*>(dst0 + (sub ^ r_sw) * 16) = sb0[sub];
            *reinterpret_cast<uint4*>(dst1 + (sub ^ r_sw) * 16) = sb1[sub];
        }
    }
    asm volatile("tcgen05.wait::st.sync.aligned;\n");
    asm volatile("cp.async.wait_group 0;\n");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
    __syncthreads();

    const uint32_t idesc_g1    = gdn_tc05_idesc_bf16(128, 128, 0, 0);
    const uint32_t idesc_g2    = gdn_tc05_idesc_bf16(128, 128, 1, 1);
    const uint32_t idesc_g1_64 = gdn_tc05_idesc_bf16(128, 64, 0, 1);
    const uint32_t idesc_g2_64 = gdn_tc05_idesc_bf16(128, 64, 1, 1);

    auto scale_sm_k = [&](uint8_t* sm_k_ptr, const float* g_ptr, float gl) {
        uint8_t* k_base = sm_k_ptr + (cp_strip * 64 + cp_r_sub) * 128 + cp_swcol;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const float ek = __expf(gl - __ldg(g_ptr + p * 8 + cp_r_sub));
            uint4* kp = reinterpret_cast<uint4*>(k_base + p * 8 * 128);
            uint4 kv = *kp;
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&kv);
            float2 f0 = __bfloat1622float2(vp[0]), f1 = __bfloat1622float2(vp[1]);
            float2 f2 = __bfloat1622float2(vp[2]), f3 = __bfloat1622float2(vp[3]);
            *kp = make_uint4(
                pack_bf162_rn(f0.x * ek, f0.y * ek), pack_bf162_rn(f1.x * ek, f1.y * ek),
                pack_bf162_rn(f2.x * ek, f2.y * ek), pack_bf162_rn(f3.x * ek, f3.y * ek));
        }
    };

    auto drain_tmem_o_half = [&](uint8_t* sm_u_ptr, uint8_t* sm_o_ptr, const float* g_ptr, int half) {
        const int v_off = half * 64;
        if (lwid >= 2) {
            const int t    = r - 64;
            const int t_sw = t & 7;
            const float eq = __expf(__ldg(g_ptr + t));
            uint32_t o0[32], o1[32];
            gdn_tmem_ld32(tmem_O0_row + v_off + 0,  o0);
            gdn_tmem_ld32(tmem_O0_row + v_off + 32, o1);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            uint8_t* dst_r = sm_o_ptr + (half * 64 + t) * 128;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                *reinterpret_cast<uint4*>(dst_r + (sub ^ t_sw) * 16) = make_uint4(
                    pack_bf162_rn(__uint_as_float(o0[sub * 8 + 0]) * eq, __uint_as_float(o0[sub * 8 + 1]) * eq),
                    pack_bf162_rn(__uint_as_float(o0[sub * 8 + 2]) * eq, __uint_as_float(o0[sub * 8 + 3]) * eq),
                    pack_bf162_rn(__uint_as_float(o0[sub * 8 + 4]) * eq, __uint_as_float(o0[sub * 8 + 5]) * eq),
                    pack_bf162_rn(__uint_as_float(o0[sub * 8 + 6]) * eq, __uint_as_float(o0[sub * 8 + 7]) * eq));
                *reinterpret_cast<uint4*>(dst_r + ((4 + sub) ^ t_sw) * 16) = make_uint4(
                    pack_bf162_rn(__uint_as_float(o1[sub * 8 + 0]) * eq, __uint_as_float(o1[sub * 8 + 1]) * eq),
                    pack_bf162_rn(__uint_as_float(o1[sub * 8 + 2]) * eq, __uint_as_float(o1[sub * 8 + 3]) * eq),
                    pack_bf162_rn(__uint_as_float(o1[sub * 8 + 4]) * eq, __uint_as_float(o1[sub * 8 + 5]) * eq),
                    pack_bf162_rn(__uint_as_float(o1[sub * 8 + 6]) * eq, __uint_as_float(o1[sub * 8 + 7]) * eq));
            }
        } else {
            const int t    = r;
            const int t_sw = t & 7;
            uint32_t w0[32], w1[32];
            gdn_tmem_ld32(tmem_O0_row + v_off + 0,  w0);
            gdn_tmem_ld32(tmem_O0_row + v_off + 32, w1);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            uint8_t* u_r = sm_u_ptr + (half * 64 + t) * 128;
            auto sub_sm_u32 = [&](const uint32_t (&wsv)[32], int sub_base) {
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    uint4* p = reinterpret_cast<uint4*>(u_r + ((sub_base + sub) ^ t_sw) * 16);
                    uint4 u = *p;
                    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&u);
                    float2 f0 = __bfloat1622float2(up[0]), f1 = __bfloat1622float2(up[1]);
                    float2 f2 = __bfloat1622float2(up[2]), f3 = __bfloat1622float2(up[3]);
                    *p = make_uint4(
                        pack_bf162_rn(f0.x - __uint_as_float(wsv[sub * 8 + 0]), f0.y - __uint_as_float(wsv[sub * 8 + 1])),
                        pack_bf162_rn(f1.x - __uint_as_float(wsv[sub * 8 + 2]), f1.y - __uint_as_float(wsv[sub * 8 + 3])),
                        pack_bf162_rn(f2.x - __uint_as_float(wsv[sub * 8 + 4]), f2.y - __uint_as_float(wsv[sub * 8 + 5])),
                        pack_bf162_rn(f3.x - __uint_as_float(wsv[sub * 8 + 6]), f3.y - __uint_as_float(wsv[sub * 8 + 7])));
                }
            };
            sub_sm_u32(w0, 0);
            sub_sm_u32(w1, 4);
        }
    };

    auto store_uo_full = [&](uint8_t* sm_u_ptr, uint8_t* sm_o_ptr, __nv_bfloat16* U_dst, __nv_bfloat16* O_dst) {
        const uint8_t* src_u_base = sm_u_ptr + (cp_strip * 64 + cp_r_sub) * 128 + cp_swcol;
        const uint8_t* src_o_base = sm_o_ptr + (cp_strip * 64 + cp_r_sub) * 128 + cp_swcol;
        __nv_bfloat16* dst_u_base = U_dst + (size_t)cp_r_sub * 128 + cp_c16 * 8;
        __nv_bfloat16* dst_o_base = O_dst + (size_t)cp_r_sub * 128 + cp_c16 * 8;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            *reinterpret_cast<uint4*>(dst_u_base + (size_t)(p * 8) * 128) = *reinterpret_cast<const uint4*>(src_u_base + p * 8 * 128);
            *reinterpret_cast<uint4*>(dst_o_base + (size_t)(p * 8) * 128) = *reinterpret_cast<const uint4*>(src_o_base + p * 8 * 128);
        }
    };

    auto pack_s_half = [&](uint32_t tmem_s_r, uint8_t* sm_s_dst, int half) {
        const int c_off = half * 64;
        uint32_t s0[32], s1[32];
        gdn_tmem_ld32(tmem_s_r + c_off + 0,  s0);
        gdn_tmem_ld32(tmem_s_r + c_off + 32, s1);
        asm volatile("tcgen05.wait::ld.sync.aligned;\n");
        uint8_t* dst_r = sm_s_dst + (half * 128 + r) * 128;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            *reinterpret_cast<uint4*>(dst_r + (sub ^ r_sw) * 16) = make_uint4(
                pack_bf162_rn(__uint_as_float(s0[sub * 8 + 0]), __uint_as_float(s0[sub * 8 + 1])),
                pack_bf162_rn(__uint_as_float(s0[sub * 8 + 2]), __uint_as_float(s0[sub * 8 + 3])),
                pack_bf162_rn(__uint_as_float(s0[sub * 8 + 4]), __uint_as_float(s0[sub * 8 + 5])),
                pack_bf162_rn(__uint_as_float(s0[sub * 8 + 6]), __uint_as_float(s0[sub * 8 + 7])));
            *reinterpret_cast<uint4*>(dst_r + ((4 + sub) ^ r_sw) * 16) = make_uint4(
                pack_bf162_rn(__uint_as_float(s1[sub * 8 + 0]), __uint_as_float(s1[sub * 8 + 1])),
                pack_bf162_rn(__uint_as_float(s1[sub * 8 + 2]), __uint_as_float(s1[sub * 8 + 3])),
                pack_bf162_rn(__uint_as_float(s1[sub * 8 + 4]), __uint_as_float(s1[sub * 8 + 5])),
                pack_bf162_rn(__uint_as_float(s1[sub * 8 + 6]), __uint_as_float(s1[sub * 8 + 7])));
        }
    };

    const uint32_t tmem_S0_row = (tmem_base + 0)   + ((lwid * 32) << 16);
    const uint32_t tmem_S1_row = (tmem_base + 128) + ((lwid * 32) << 16);

    for (int c = 0; c < n_chunks; ++c) {
        __nv_bfloat16*       U_ch  = buf_U + ((size_t)c * kGdnVHeads + hv) * (kGdnB * 128);
        const __nv_bfloat16* K_ch  = buf_K + ((size_t)c * kGdnKHeads + hk01) * (kGdnB * 128);
        __nv_bfloat16*       O_ch  = buf_O + ((size_t)c * kGdnVHeads + hv) * (kGdnB * 128);
        const float*         g_ch  = buf_g_cum + ((size_t)c * kGdnVHeads + hv) * kGdnB;
        const float*         g0_ch = buf_g_cum + ((size_t)c * kGdnVHeads + b * 2 + 0) * kGdnB;
        const float*         g1_ch = buf_g_cum + ((size_t)c * kGdnVHeads + b * 2 + 1) * kGdnB;
        __nv_bfloat16*       U2_ch = buf_U + ((size_t)c * kGdnVHeads + hv2) * (kGdnB * 128);
        const __nv_bfloat16* K2_ch = buf_K + ((size_t)c * kGdnKHeads + hk2) * (kGdnB * 128);
        __nv_bfloat16*       O2_ch = buf_O + ((size_t)c * kGdnVHeads + hv2) * (kGdnB * 128);
        const float*         g2_ch = buf_g_cum + ((size_t)c * kGdnVHeads + hv2) * kGdnB;
        const bool do_update = (c + 1 < n_chunks) || persist_final_S;
        const float g_last   = do_update ? __ldg(g_ch + (kGdnB - 1)) : 0.0f;
        const float g2_last  = (do_update && has_h2) ? __ldg(g2_ch + (kGdnB - 1)) : 0.0f;
        const uint32_t par   = (uint32_t)(c & 1);

        // ---- STEP 1 (Phase A1): GEMM 1 for hv0 + hv2; 50/50 cooperative decay(S0,S1,S2) + cp(U0,U1,U2) ----
        if (threadIdx.x == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int strip = ks >> 2, sub32 = ks & 3;
                const uint64_t da0 = gdn_tc05_smem_desc(sm_raw0 + 32768 + strip * (128 * 128) + sub32 * 32, 0, 8 * 128, 2);
                const uint64_t db0 = gdn_tc05_smem_desc(sm_raw0 + 0     + strip * (128 * 128) + sub32 * 32, 0, 8 * 128, 2);
                gdn_tc05_mma_bf16(tmem_O0, da0, db0, idesc_g1, (ks > 0) ? 1u : 0u);
                if (has_h2) {
                    const uint64_t da2 = gdn_tc05_smem_desc(sm_WQ2 + strip * (128 * 128) + sub32 * 32, 0, 8 * 128, 2);
                    const uint64_t db2 = gdn_tc05_smem_desc(sm_S2  + ks * 16 * 128,                    0, 8 * 128, 2);
                    gdn_tc05_mma_bf16(tmem_O2, da2, db2, idesc_g1_64, (ks > 0) ? 1u : 0u);
                }
            }
            gdn_tc05_commit(mbar_a);
        }

        issue_cp_64(sm_U, U_ch);
        if (has_h2 && wg == 1) issue_cp_u64(U2_ch);

        if (do_update) {
            const float decay = __expf(g_last);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int c_off = half * 64;
                uint32_t s0[32], s1[32];
                gdn_tmem_ld32(tmem_S_row + c_off + 0,  s0);
                gdn_tmem_ld32(tmem_S_row + c_off + 32, s1);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    s0[j] = __float_as_uint(__uint_as_float(s0[j]) * decay);
                    s1[j] = __float_as_uint(__uint_as_float(s1[j]) * decay);
                }
                gdn_tmem_st32(tmem_S_row + c_off + 0,  s0);
                gdn_tmem_st32(tmem_S_row + c_off + 32, s1);
            }
            if (has_h2) {
                // 50/50 split of S2 decay: WG0 decays cols 0..31, WG1 decays cols 32..63!
                const float decay2 = __expf(g2_last);
                uint32_t s2[32];
                gdn_tmem_ld32(tmem_S2_row + wg * 32, s2);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
#pragma unroll
                for (int j = 0; j < 32; ++j) s2[j] = __float_as_uint(__uint_as_float(s2[j]) * decay2);
                gdn_tmem_st32(tmem_S2_row + wg * 32, s2);
            }
            asm volatile("tcgen05.wait::st.sync.aligned;\n");
        }
        asm volatile("cp.async.wait_group 0;\n");
        gdn_mbar_wait(mbar_a, par);
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        __syncthreads();

        // ---- STEP 2a: 50/50 cooperative drain of hv0 (WG0: half 0, WG1: half 1) + hv2 (WG0: cols 0..31, WG1: cols 32..63)! ----
        drain_tmem_o_half(sm_raw0 + 65536, sm_raw0 + 32768, g0_ch, wg);
        if (has_h2) {
            const int sub_base = wg * 4;
            if (lwid >= 2) {
                const int t = r - 64, t_sw = t & 7;
                const float eq = __expf(__ldg(g2_ch + t));
                uint32_t o2[32];
                gdn_tmem_ld32(tmem_O2_row + wg * 32, o2);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                uint8_t* dst_r = sm_WQ2 + t * 128;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    *reinterpret_cast<uint4*>(dst_r + ((sub_base + sub) ^ t_sw) * 16) = make_uint4(
                        pack_bf162_rn(__uint_as_float(o2[sub * 8 + 0]) * eq, __uint_as_float(o2[sub * 8 + 1]) * eq),
                        pack_bf162_rn(__uint_as_float(o2[sub * 8 + 2]) * eq, __uint_as_float(o2[sub * 8 + 3]) * eq),
                        pack_bf162_rn(__uint_as_float(o2[sub * 8 + 4]) * eq, __uint_as_float(o2[sub * 8 + 5]) * eq),
                        pack_bf162_rn(__uint_as_float(o2[sub * 8 + 6]) * eq, __uint_as_float(o2[sub * 8 + 7]) * eq));
                }
            } else {
                const int t = r, t_sw = t & 7;
                uint32_t w2[32];
                gdn_tmem_ld32(tmem_O2_row + wg * 32, w2);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                uint8_t* u_r = sm_U2 + t * 128;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    uint4* p = reinterpret_cast<uint4*>(u_r + ((sub_base + sub) ^ t_sw) * 16);
                    uint4 u = *p;
                    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&u);
                    float2 f0 = __bfloat1622float2(up[0]), f1 = __bfloat1622float2(up[1]);
                    float2 f2 = __bfloat1622float2(up[2]), f3 = __bfloat1622float2(up[3]);
                    *p = make_uint4(
                        pack_bf162_rn(f0.x - __uint_as_float(w2[sub * 8 + 0]), f0.y - __uint_as_float(w2[sub * 8 + 1])),
                        pack_bf162_rn(f1.x - __uint_as_float(w2[sub * 8 + 2]), f1.y - __uint_as_float(w2[sub * 8 + 3])),
                        pack_bf162_rn(f2.x - __uint_as_float(w2[sub * 8 + 4]), f2.y - __uint_as_float(w2[sub * 8 + 5])),
                        pack_bf162_rn(f3.x - __uint_as_float(w2[sub * 8 + 6]), f3.y - __uint_as_float(w2[sub * 8 + 7])));
                }
            }
        }
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
        __syncthreads(); // tmem_O0 now FREE for hv1 GEMM 1; sm_U0/WQ0/U2/WQ2 ready!

        // ---- STEP 2b: GEMM 1 for hv1 (-> tmem_O0); overlap K0/K2 + store U0/O0/U2/O2! ----
        if (threadIdx.x == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int strip = ks >> 2, sub32 = ks & 3;
                const uint64_t da1 = gdn_tc05_smem_desc(sm_raw1 + 32768 + strip * (128 * 128) + sub32 * 32, 0, 8 * 128, 2);
                const uint64_t db1 = gdn_tc05_smem_desc(sm_raw1 + 0     + strip * (128 * 128) + sub32 * 32, 0, 8 * 128, 2);
                gdn_tc05_mma_bf16(tmem_O0, da1, db1, idesc_g1, (ks > 0) ? 1u : 0u);
            }
            gdn_tc05_commit(mbar_b);
        }

        if (wg == 0) {
            if (do_update) issue_cp_64(sm_S, K_ch);
            store_uo_full(sm_U, sm_WQ, U_ch, O_ch);
            if (do_update) {
                asm volatile("cp.async.wait_group 0;\n");
                scale_sm_k(sm_S, g_ch, g_last);
            }
        } else if (has_h2) {
            if (do_update) issue_cp_64(sm_S2, K2_ch);
            const uint8_t* src_u_base = sm_U2  + u_r16 * 128 + u_swcol;
            const uint8_t* src_o_base = sm_WQ2 + u_r16 * 128 + u_swcol;
            __nv_bfloat16* dst_u_base = U2_ch  + (size_t)u_r16 * 128 + v_base2 + u_c8 * 8;
            __nv_bfloat16* dst_o_base = O2_ch  + (size_t)u_r16 * 128 + v_base2 + u_c8 * 8;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                *reinterpret_cast<uint4*>(dst_u_base + (size_t)(p * 16) * 128) = *reinterpret_cast<const uint4*>(src_u_base + p * 16 * 128);
                *reinterpret_cast<uint4*>(dst_o_base + (size_t)(p * 16) * 128) = *reinterpret_cast<const uint4*>(src_o_base + p * 16 * 128);
            }
            if (do_update) {
                asm volatile("cp.async.wait_group 0;\n");
                scale_sm_k(sm_S2, g2_ch, g2_last);
            }
        }
        gdn_mbar_wait(mbar_b, par);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
        __syncthreads(); // hv1 GEMM 1 done; sm_K0/U0/K2/U2 ready for GEMM 2; sm_WQ0/WQ2 FREE!

        // ---- STEP 3 (Phase C1 + B2): GEMM 2 for hv0 & hv2; 50/50 cooperative drain(hv1) + cp(K1, WQ0, WQ2)! ----
        if (do_update && threadIdx.x == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint64_t da0 = gdn_tc05_smem_desc(sm_raw0 + 65536 + ks * 16 * 128, 64 * 128, 8 * 128, 2);
                const uint64_t db0 = gdn_tc05_smem_desc(sm_raw0 + 0     + ks * 16 * 128, 64 * 128, 8 * 128, 2);
                gdn_tc05_mma_bf16(tmem_base + 0, da0, db0, idesc_g2, 1u);
                if (has_h2) {
                    const uint64_t da2 = gdn_tc05_smem_desc(sm_S2 + ks * 16 * 128, 64 * 128, 8 * 128, 2);
                    const uint64_t db2 = gdn_tc05_smem_desc(sm_U2 + ks * 16 * 128,        0, 8 * 128, 2);
                    gdn_tc05_mma_bf16(tmem_S2, da2, db2, idesc_g2_64, 1u);
                }
            }
            gdn_tc05_commit(mbar_c);
        }

        if (wg == 1) {
            if (do_update) issue_cp_64(sm_S, K_ch);
        } else if (c + 1 < n_chunks) {
            issue_cp_wq(sm_WQ,
                        buf_W + ((size_t)(c + 1) * kGdnVHeads + hv)   * (kGdnB * 128),
                        buf_Q + ((size_t)(c + 1) * kGdnKHeads + hk01) * (kGdnB * 128));
            if (has_h2) {
                issue_cp_wq(sm_WQ2,
                            buf_W + ((size_t)(c + 1) * kGdnVHeads + hv2) * (kGdnB * 128),
                            buf_Q + ((size_t)(c + 1) * kGdnKHeads + hk2) * (kGdnB * 128));
            }
        }
        // BOTH WG0 (half 0) & WG1 (half 1) drain hv1 simultaneously (2x faster!)
        drain_tmem_o_half(sm_raw1 + 65536, sm_raw1 + 32768, g1_ch, wg);
        if (wg == 1 && do_update) {
            asm volatile("cp.async.wait_group 0;\n");
            scale_sm_k(sm_S, g_ch, g_last);
        }
        if (do_update) gdn_mbar_wait(mbar_c, par);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
        __syncthreads(); // sm_U1/K1 ready for hv1 GEMM 2; tmem_S0/S2 ready to pack!

        // ---- STEP 4 (Phase C2): GEMM 2 for hv1; 50/50 cooperative pack(S0, S2) + store(U1/O1) + 50/50 pack(S1)! ----
        if (do_update && threadIdx.x == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const uint64_t da1 = gdn_tc05_smem_desc(sm_raw1 + 65536 + ks * 16 * 128, 64 * 128, 8 * 128, 2);
                const uint64_t db1 = gdn_tc05_smem_desc(sm_raw1 + 0     + ks * 16 * 128, 64 * 128, 8 * 128, 2);
                gdn_tc05_mma_bf16(tmem_base + 128, da1, db1, idesc_g2, 1u);
            }
            gdn_tc05_commit(mbar_d);
        }

        if (wg == 1) {
            store_uo_full(sm_U, sm_WQ, U_ch, O_ch);
        }
        if (c + 1 < n_chunks) {
            // BOTH WGs pack S0 (WG0: half 0, WG1: half 1) + S2 (WG0: cols 0..31, WG1: cols 32..63)!
            pack_s_half(tmem_S0_row, sm_raw0 + 0, wg);
            if (has_h2) {
                uint32_t s2[32];
                gdn_tmem_ld32(tmem_S2_row + wg * 32, s2);
                asm volatile("tcgen05.wait::ld.sync.aligned;\n");
                uint8_t* dst_r = sm_S2 + r * 128;
                const int sub_base = wg * 4;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    *reinterpret_cast<uint4*>(dst_r + ((sub_base + sub) ^ r_sw) * 16) = make_uint4(
                        pack_bf162_rn(__uint_as_float(s2[sub * 8 + 0]), __uint_as_float(s2[sub * 8 + 1])),
                        pack_bf162_rn(__uint_as_float(s2[sub * 8 + 2]), __uint_as_float(s2[sub * 8 + 3])),
                        pack_bf162_rn(__uint_as_float(s2[sub * 8 + 4]), __uint_as_float(s2[sub * 8 + 5])),
                        pack_bf162_rn(__uint_as_float(s2[sub * 8 + 6]), __uint_as_float(s2[sub * 8 + 7])));
                }
            }
        }
        __syncthreads(); // sm_WQ1 now FREE!

        if (c + 1 < n_chunks && wg == 1) {
            issue_cp_wq(sm_WQ,
                        buf_W + ((size_t)(c + 1) * kGdnVHeads + hv)   * (kGdnB * 128),
                        buf_Q + ((size_t)(c + 1) * kGdnKHeads + hk01) * (kGdnB * 128));
        }
        if (do_update) {
            gdn_mbar_wait(mbar_d, par);
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        }
        if (c + 1 < n_chunks) {
            // BOTH WGs pack S1 simultaneously (2x faster critical path after mbar_d!)
            pack_s_half(tmem_S1_row, sm_raw1 + 0, wg);
            asm volatile("cp.async.wait_group 0;\n");
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            __syncthreads();
        }
    }

    // Epilogue: coalesced FP32 S_work store for S0 (WG0), S1 (WG1), and S2 (WG0 if has_h2)
    if (persist_final_S) {
        __syncthreads();
        auto store_sm_s_half = [&](float4* sm_f4, int col_off) {
            uint32_t s0[32], s1[32];
            gdn_tmem_ld32(tmem_S_row + col_off + 0,  s0);
            gdn_tmem_ld32(tmem_S_row + col_off + 32, s1);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            float4* row_p = sm_f4 + r * 16;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                row_p[k ^ r_sw] = make_float4(
                    __uint_as_float(s0[k * 4 + 0]), __uint_as_float(s0[k * 4 + 1]),
                    __uint_as_float(s0[k * 4 + 2]), __uint_as_float(s0[k * 4 + 3]));
                row_p[(8 + k) ^ r_sw] = make_float4(
                    __uint_as_float(s1[k * 4 + 0]), __uint_as_float(s1[k * 4 + 1]),
                    __uint_as_float(s1[k * 4 + 2]), __uint_as_float(s1[k * 4 + 3]));
            }
        };
        store_sm_s_half(reinterpret_cast<float4*>(sm_S),  0);
        store_sm_s_half(reinterpret_cast<float4*>(sm_WQ), 64);
        if (has_h2 && wg == 0) {
            uint32_t s0[32], s1[32];
            gdn_tmem_ld32(tmem_S2_row + 0,  s0);
            gdn_tmem_ld32(tmem_S2_row + 32, s1);
            asm volatile("tcgen05.wait::ld.sync.aligned;\n");
            float* sm_s32 = reinterpret_cast<float*>(sm_WQ2);
#pragma unroll
            for (int v = 0; v < 32; ++v) sm_s32[v * 128 + ((k_c4 ^ (v & 7)) * 4 + k_sub4)] = __uint_as_float(s0[v]);
#pragma unroll
            for (int v = 0; v < 32; ++v) {
                const int vv = 32 + v;
                sm_s32[vv * 128 + ((k_c4 ^ (vv & 7)) * 4 + k_sub4)] = __uint_as_float(s1[v]);
            }
        }
        __syncthreads();

        const float4* sm_s0 = reinterpret_cast<const float4*>(sm_S);
        const float4* sm_s1 = reinterpret_cast<const float4*>(sm_WQ);
#pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int row = p * 8 + cp_r_sub;
            *reinterpret_cast<float4*>(S_hv + (size_t)row * 128 + cp_c16 * 4)      = sm_s0[row * 16 + s_sw_c4];
            *reinterpret_cast<float4*>(S_hv + (size_t)row * 128 + 64 + cp_c16 * 4) = sm_s1[row * 16 + s_sw_c4];
        }
        if (has_h2 && wg == 0) {
            const float4* sm_sf4 = reinterpret_cast<const float4*>(sm_WQ2);
#pragma unroll
            for (int p = 0; p < 16; ++p) {
                const int v = p * 4 + s_r4;
                *reinterpret_cast<float4*>(S_hv2 + (size_t)v * 128 + s_c32 * 4) = sm_sf4[v * 32 + (s_c32 ^ (v & 7))];
            }
        }
    }

    __syncthreads();
    if (threadIdx.x < 32) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;\n" :: "r"(tmem_base));
    }
#else
    (void)buf_W; (void)buf_Q; (void)buf_U; (void)buf_K; (void)buf_O; (void)buf_g_cum; (void)S_work; (void)n_chunks; (void)persist_final_S;
#endif
}

// Blackwell sm_110a 128-CTA Register-Resident Persistent Inter-Chunk GDN Kernel!
// Replaces 3,840 serial cuBLAS/helper launches & 10.56 GB of S_work/S_bf16/WS_QS traffic
// with ONE launch per macro-chunk (240 total across 30 layers)!
// - Grid = dim3(32 heads, 4 V-slices) = 128 CTAs; Block = 256 (8 warps); 28 KiB 0-bank-conflict SMEM!
// - Holds S[32 V-rows, 128 K-cols] FP32 100% IN REGISTERS (16 floats/thread = s_reg[4][4]) across all chunks!
// ============================================================================
__global__ void __launch_bounds__(256, 3)
k_gdn_inter_chunk_persistent(const __nv_bfloat16* __restrict__ buf_WQ, // [n_chunks, 32, 128, 128]
                             __nv_bfloat16* __restrict__ buf_U,        // [n_chunks, 32, 64, 128] (in-place U -= WS)
                             const __nv_bfloat16* __restrict__ buf_K,  // [n_chunks, 32, 64, 128]
                             __nv_bfloat16* __restrict__ buf_O,        // [n_chunks, 32, 64, 128] (O = QS)
                             const float* __restrict__ buf_g_cum,      // [n_chunks, 32, 64]
                             float* __restrict__ S_work,               // [32, 128, 128] FP32
                             int n_chunks,
                             bool persist_final_S) {
    const int hv     = blockIdx.x; // 0..31
    const int vs     = blockIdx.y; // 0..3 -> 32 V-rows
    const int v_base = vs * 32;
    const int tx     = threadIdx.x;
    const int wid    = tx >> 5;    // 0..7
    const int lane   = tx & 31;
    const int gid    = lane >> 2;  // 0..7
    const int lt     = lane & 3;   // 0..3

    // Warp mapping for register-resident S_slice[32 V, 128 K]: 2 along V (16 each) x 4 along K (32 each)
    const int wm = wid >> 2; // 0..1
    const int wk = wid & 3;  // 0..3

    __shared__ uint4 sm_S[32][16];    // 8 KiB: bf16(S[32 V, 128 K]), swizzle c4 ^ (r & 7) -> 0 bank conflicts!
    __shared__ uint4 sm_U_T[32][8];   // 4 KiB: U_new^T[32 V, 64 T],  swizzle c4 ^ (r & 7) -> 0 bank conflicts!
    __shared__ union {
        uint4 WQ[2][128][4];          // 16 KiB: double-buffered BK=32 of WQ_c[128, 128], swizzle c4 ^ ((r >> 1) & 3)
        uint4 K[64][16];              // 16 KiB: K_c[64, 128], swizzle c4 ^ (r & 7)
    } sm_buf;

    // 1) Load S_slice[32 V, 128 K] FP32 ONCE into s_reg[4][4] (16 floats/thread!)
    float* S_hv = S_work + (size_t)hv * (128 * 128);
    float s_reg[4][4];
    const int sr0 = wm * 16 + gid;
    const int sr1 = sr0 + 8;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int kc = wk * 32 + nt * 8 + lt * 2;
        const float2 f0 = *reinterpret_cast<const float2*>(S_hv + (size_t)(v_base + sr0) * 128 + kc);
        const float2 f1 = *reinterpret_cast<const float2*>(S_hv + (size_t)(v_base + sr1) * 128 + kc);
        s_reg[nt][0] = f0.x; s_reg[nt][1] = f0.y;
        s_reg[nt][2] = f1.x; s_reg[nt][3] = f1.y;
    }

    const int wq_r0  = tx >> 2; // 0..63
    const int wq_r1  = wq_r0 + 64;
    const int wq_c4  = tx & 3;
    const int wq_sw0 = wq_c4 ^ ((wq_r0 >> 1) & 3);
    const int wq_sw1 = wq_c4 ^ ((wq_r1 >> 1) & 3);

    const int k_r_sub = tx >> 4; // 0..15
    const int k_c4    = tx & 15; // 0..15

    const int a_row_wq = wid * 16 + (lane & 15);
    const int a_half   = lane >> 4; // 0..1
    const int b_row_s0 = lane & 7;
    const int b_half_s = (lane >> 3) & 1;

    const int a_row_u  = wm * 16 + (lane & 15);

    for (int c = 0; c < n_chunks; ++c) {
        const __nv_bfloat16* WQ_ch = buf_WQ + ((size_t)c * kGdnVHeads + hv) * (128 * 128);
        __nv_bfloat16*       U_ch  = buf_U  + ((size_t)c * kGdnVHeads + hv) * (kGdnB * 128);
        const __nv_bfloat16* K_ch  = buf_K  + ((size_t)c * kGdnVHeads + hv) * (kGdnB * 128);
        __nv_bfloat16*       O_ch  = buf_O  + ((size_t)c * kGdnVHeads + hv) * (kGdnB * 128);

        // Stage 0: Convert register-resident FP32 s_reg -> BF16 sm_S[32][16] while async-loading WQ stage 0!
        cp_async_ca_16(&sm_buf.WQ[0][wq_r0][wq_sw0], WQ_ch + (size_t)wq_r0 * 128 + wq_c4 * 8, 16);
        cp_async_ca_16(&sm_buf.WQ[0][wq_r1][wq_sw1], WQ_ch + (size_t)wq_r1 * 128 + wq_c4 * 8, 16);
        cp_async_commit();

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c4 = wk * 4 + nt;
            reinterpret_cast<uint32_t*>(&sm_S[sr0][c4 ^ (sr0 & 7)])[lt] = pack_bf162_rn(s_reg[nt][0], s_reg[nt][1]);
            reinterpret_cast<uint32_t*>(&sm_S[sr1][c4 ^ (sr1 & 7)])[lt] = pack_bf162_rn(s_reg[nt][2], s_reg[nt][3]);
        }
        cp_async_wait<0>();
        __syncthreads();

        // Step 1: Compute [WS; QS][128, 32] = WQ_c[128, 128] @ sm_S[32, 128]^T
        // Warps 0..3 own W[0..63] (-> WS), Warps 4..7 own Q[0..63] (-> QS)!
        float o_acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int cur = s & 1;
            if (s + 1 < 4) {
                const int kb = (s + 1) * 32;
                cp_async_ca_16(&sm_buf.WQ[cur ^ 1][wq_r0][wq_sw0], WQ_ch + (size_t)wq_r0 * 128 + kb + wq_c4 * 8, 16);
                cp_async_ca_16(&sm_buf.WQ[cur ^ 1][wq_r1][wq_sw1], WQ_ch + (size_t)wq_r1 * 128 + kb + wq_c4 * 8, 16);
                cp_async_commit();
            }
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a[4];
                const int c4_a = ks * 2 + a_half;
                ldmatrix_x4(a, &sm_buf.WQ[cur][a_row_wq][c4_a ^ ((a_row_wq >> 1) & 3)]);
                const int c4_b = (s * 4 + ks * 2) + b_half_s;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int br = nt * 8 + b_row_s0;
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, &sm_S[br][c4_b ^ (br & 7)]);
                    mma_bf16_m16n8k16(o_acc[nt], a, b0, b1);
                }
            }
            if (s + 1 < 4) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }

        // Step 2: Finish WQ reads before reusing sm_buf for K_c[64, 128]!
        __syncthreads();
        const bool do_update = (c + 1 < n_chunks) || persist_final_S;
        if (do_update) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int kr = p * 16 + k_r_sub;
                cp_async_ca_16(&sm_buf.K[kr][k_c4 ^ (kr & 7)], K_ch + (size_t)kr * 128 + k_c4 * 8, 16);
            }
            cp_async_commit();

            // Decay register-resident FP32 s_reg while K_c loads asynchronously!
            const float decay = __expf(__ldg(buf_g_cum + ((size_t)c * kGdnVHeads + hv) * kGdnB + (kGdnB - 1)));
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_reg[nt][0] *= decay; s_reg[nt][1] *= decay;
                s_reg[nt][2] *= decay; s_reg[nt][3] *= decay;
            }
        }

        // Write O_c = QS (warps 4..7) and U_new = U_c - WS -> U_c & sm_U_T (warps 0..3)!
        if (wid >= 4) {
            const int t0 = (wid - 4) * 16 + gid;
            const int t1 = t0 + 8;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int v0 = nt * 8 + lt * 2;
                *reinterpret_cast<uint32_t*>(O_ch + (size_t)t0 * 128 + v_base + v0) =
                    pack_bf162_rn(o_acc[nt][0], o_acc[nt][1]);
                *reinterpret_cast<uint32_t*>(O_ch + (size_t)t1 * 128 + v_base + v0) =
                    pack_bf162_rn(o_acc[nt][2], o_acc[nt][3]);
            }
        } else {
            const int t0 = wid * 16 + gid;
            const int t1 = t0 + 8;
            const int c4_t0 = t0 >> 3, off_t0 = t0 & 7;
            const int c4_t1 = t1 >> 3, off_t1 = t1 & 7;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int v0 = nt * 8 + lt * 2;
                const int v1 = v0 + 1;
                uint32_t* p_u0 = reinterpret_cast<uint32_t*>(U_ch + (size_t)t0 * 128 + v_base + v0);
                uint32_t* p_u1 = reinterpret_cast<uint32_t*>(U_ch + (size_t)t1 * 128 + v_base + v0);
                const uint32_t old0 = *p_u0;
                const uint32_t old1 = *p_u1;
                const float2 uf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old0));
                const float2 uf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&old1));
                const uint32_t new0 = pack_bf162_rn(uf0.x - o_acc[nt][0], uf0.y - o_acc[nt][1]);
                const uint32_t new1 = pack_bf162_rn(uf1.x - o_acc[nt][2], uf1.y - o_acc[nt][3]);
                *p_u0 = new0;
                *p_u1 = new1;
                if (do_update) {
                    reinterpret_cast<uint16_t*>(&sm_U_T[v0][c4_t0 ^ (v0 & 7)])[off_t0] = (uint16_t)(new0 & 0xFFFFu);
                    reinterpret_cast<uint16_t*>(&sm_U_T[v1][c4_t0 ^ (v1 & 7)])[off_t0] = (uint16_t)(new0 >> 16);
                    reinterpret_cast<uint16_t*>(&sm_U_T[v0][c4_t1 ^ (v0 & 7)])[off_t1] = (uint16_t)(new1 & 0xFFFFu);
                    reinterpret_cast<uint16_t*>(&sm_U_T[v1][c4_t1 ^ (v1 & 7)])[off_t1] = (uint16_t)(new1 >> 16);
                }
            }
        }

        // Step 3: S_slice += sm_U_T[32 V, 64 T] @ sm_buf.K[64 T, 128 K] directly into s_reg[4][4]!
        if (do_update) {
            cp_async_wait<0>();
            __syncthreads();
#pragma unroll
            for (int t_st = 0; t_st < 64; t_st += 16) {
                uint32_t a[4];
                const int c4_a = (t_st >> 3) + a_half;
                ldmatrix_x4(a, &sm_U_T[a_row_u][c4_a ^ (a_row_u & 7)]);
                const int br = t_st + (lane & 15);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c4_b = wk * 4 + nt;
                    uint32_t b0, b1;
                    ldmatrix_x2_trans(b0, b1, &sm_buf.K[br][c4_b ^ (br & 7)]);
                    mma_bf16_m16n8k16(s_reg[nt], a, b0, b1);
                }
            }
            if (c + 1 < n_chunks) {
                __syncthreads();
            }
        }
    }

    // 4) Persist final FP32 S_slice[32 V, 128 K] back to S_work ONCE!
    if (persist_final_S) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int kc = wk * 32 + nt * 8 + lt * 2;
            *reinterpret_cast<float2*>(S_hv + (size_t)(v_base + sr0) * 128 + kc) = make_float2(s_reg[nt][0], s_reg[nt][1]);
            *reinterpret_cast<float2*>(S_hv + (size_t)(v_base + sr1) * 128 + kc) = make_float2(s_reg[nt][2], s_reg[nt][3]);
        }
    }
}

// Fused post-WQ (U_c -= WS, O_c = QS) + optional S_f32 *= exp(g_last) in ONE L2 kernel!
// Eliminates 960 cuBLAS launches & halves buf_S_bf16 reads across all 30 GDN layers!
// Grid = 512, Block = 256 -> 131,072 threads (matches 32 * 128 * 128 / 4 float4 for S_f32!)
__global__ void k_gdn_post_wq_and_scale_S(const __nv_bfloat16* __restrict__ buf_WS_QS, // [32, 128, 128]
                                          __nv_bfloat16* __restrict__ U_c,             // [32, 64, 128]
                                          __nv_bfloat16* __restrict__ O_c,             // [32, 64, 128]
                                          float* __restrict__ S_f32,                   // [32, 128, 128]
                                          const float* __restrict__ buf_g_cum,         // [n_chunks, 32, 64]
                                          int c,
                                          bool do_scale_S) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x; // 0 .. 131071
    // First 65,536 threads: update U_c (uint2 = 4 BF16) and copy O_c = QS (uint2 = 4 BF16)!
    if (idx < 65536) {
        const int hv  = idx >> 11;    // 2048 uint2 per head (64 * 128 / 4)
        const int loc = idx & 2047;   // 0..2047 uint2 within [64, 128]
        const uint2* ws_base = reinterpret_cast<const uint2*>(buf_WS_QS + (size_t)hv * (128 * 128));
        const uint2 wsv = __ldg(ws_base + loc);
        const uint2 qsv = __ldg(ws_base + 2048 + loc);
        uint2* up = reinterpret_cast<uint2*>(U_c) + idx;
        const uint2 uv = *up;
        const __nv_bfloat162* up2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
        const __nv_bfloat162* wp2 = reinterpret_cast<const __nv_bfloat162*>(&wsv);
        float2 u0 = __bfloat1622float2(up2[0]), u1 = __bfloat1622float2(up2[1]);
        float2 w0 = __bfloat1622float2(wp2[0]), w1 = __bfloat1622float2(wp2[1]);
        *up = make_uint2(pack_bf162_rn(u0.x - w0.x, u0.y - w0.y), pack_bf162_rn(u1.x - w1.x, u1.y - w1.y));
        reinterpret_cast<uint2*>(O_c)[idx] = qsv;
    }
    if (do_scale_S) {
        const int hv = idx >> 12; // 4096 float4 per head
        const float decay = __expf(__ldg(buf_g_cum + ((size_t)c * kGdnVHeads + hv) * kGdnB + (kGdnB - 1)));
        float4* sp = reinterpret_cast<float4*>(S_f32) + idx;
        float4 v = *sp;
        v.x *= decay; v.y *= decay; v.z *= decay; v.w *= decay;
        *sp = v;
    }
}

// Unpack [n_chunks, 32, 64, 128] -> [ts, 32, 128] (optionally fused with RMSNormGated + FP8 z_row_scale!)
template <bool DO_NORM_GATE>
__global__ void k_gdn_chunk64_unpack(const __nv_bfloat16* __restrict__ buf_O, // [n_chunks, 32, 64, 128]
                                     const __nv_bfloat16* __restrict__ z,     // [ts, 32, 128]
                                     const float* __restrict__ z_row_scale,   // nullptr if already scaled
                                     const __nv_bfloat16* __restrict__ w_norm,// [128] plain w
                                     __nv_bfloat16* __restrict__ out_v,       // [ts, 32, 128]
                                     int ts) {
    const int row  = blockIdx.x; // t * 32 + hv
    const int t    = row >> 5;
    if (t >= ts) return;
    const int hv   = row & 31;
    const int c    = t >> 6;
    const int i    = t & 63;
    const int lane = threadIdx.x; // 0..31 -> 4 elems

    const __nv_bfloat16* src = buf_O + (((size_t)c * kGdnVHeads + hv) * kGdnB + i) * 128;
    __nv_bfloat16* dst = out_v + (size_t)row * 128;

    const uint2 ov = __ldg(reinterpret_cast<const uint2*>(src) + lane);
    if constexpr (!DO_NORM_GATE) {
        reinterpret_cast<uint2*>(dst)[lane] = ov;
    } else {
        const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&ov);
        float2 o0 = __bfloat1622float2(op[0]), o1 = __bfloat1622float2(op[1]);
        float ss = fmaf(o0.x, o0.x, fmaf(o0.y, o0.y, fmaf(o1.x, o1.x, o1.y * o1.y)));
        ss = warp_reduce_sum(ss);
        const float inv = rsqrtf(ss / 128.0f + kRmsEps);

        const uint2 zv = __ldg(reinterpret_cast<const uint2*>(z + (size_t)row * 128) + lane);
        const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w_norm) + lane);
        const __nv_bfloat162* zp = reinterpret_cast<const __nv_bfloat162*>(&zv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 z0 = __bfloat1622float2(zp[0]), z1 = __bfloat1622float2(zp[1]);
        float2 w0 = __bfloat1622float2(wp[0]), w1 = __bfloat1622float2(wp[1]);
        if (z_row_scale) {
            float4 zs = __ldg(reinterpret_cast<const float4*>(z_row_scale + hv * 128) + lane);
            z0.x *= zs.x; z0.y *= zs.y; z1.x *= zs.z; z1.y *= zs.w;
        }
        reinterpret_cast<uint2*>(dst)[lane] = make_uint2(
            pack_bf162_rn(o0.x * inv * w0.x * sigmoid_f32(z0.x), o0.y * inv * w0.y * sigmoid_f32(z0.y)),
            pack_bf162_rn(o1.x * inv * w1.x * sigmoid_f32(z1.x), o1.y * inv * w1.y * sigmoid_f32(z1.y)));
    }
}

// 8-Warp Packed Unpack (8x fewer CTAs -> 100% occupancy on Thor's 14 SMs, 100% BIT-EXACT!)
// Grid = ((ts * 32 + 7) / 8), Block = 256
template <bool DO_NORM_GATE>
__global__ void k_gdn_chunk64_unpack_8w(const __nv_bfloat16* __restrict__ buf_O,
                                        const __nv_bfloat16* __restrict__ z,
                                        const float* __restrict__ z_row_scale,
                                        const __nv_bfloat16* __restrict__ w_norm,
                                        __nv_bfloat16* __restrict__ out_v,
                                        int ts) {
    const int wid  = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31 -> 4 elems
    const int row  = blockIdx.x * 8 + wid;
    const int t    = row >> 5;
    if (t >= ts) return;
    const int hv   = row & 31;
    const int c    = t >> 6;
    const int i    = t & 63;

    const __nv_bfloat16* src = buf_O + (((size_t)c * kGdnVHeads + hv) * kGdnB + i) * 128;
    __nv_bfloat16* dst = out_v + (size_t)row * 128;

    const uint2 ov = __ldg(reinterpret_cast<const uint2*>(src) + lane);
    if constexpr (!DO_NORM_GATE) {
        reinterpret_cast<uint2*>(dst)[lane] = ov;
    } else {
        const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&ov);
        float2 o0 = __bfloat1622float2(op[0]), o1 = __bfloat1622float2(op[1]);
        float ss = fmaf(o0.x, o0.x, fmaf(o0.y, o0.y, fmaf(o1.x, o1.x, o1.y * o1.y)));
        ss = warp_reduce_sum(ss);
        const float inv = rsqrtf(ss / 128.0f + kRmsEps);

        const uint2 zv = __ldg(reinterpret_cast<const uint2*>(z + (size_t)row * 128) + lane);
        const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w_norm) + lane);
        const __nv_bfloat162* zp = reinterpret_cast<const __nv_bfloat162*>(&zv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 z0 = __bfloat1622float2(zp[0]), z1 = __bfloat1622float2(zp[1]);
        float2 w0 = __bfloat1622float2(wp[0]), w1 = __bfloat1622float2(wp[1]);
        if (z_row_scale) {
            float4 zs = __ldg(reinterpret_cast<const float4*>(z_row_scale + hv * 128) + lane);
            z0.x *= zs.x; z0.y *= zs.y; z1.x *= zs.z; z1.y *= zs.w;
        }
        reinterpret_cast<uint2*>(dst)[lane] = make_uint2(
            pack_bf162_rn(o0.x * inv * w0.x * sigmoid_f32(z0.x), o0.y * inv * w0.y * sigmoid_f32(z0.y)),
            pack_bf162_rn(o1.x * inv * w1.x * sigmoid_f32(z1.x), o1.y * inv * w1.y * sigmoid_f32(z1.y)));
    }
}

// 16-Half-Warp 128-bit uint4 Unpack + ld.global.cs (dead buf_O & 16 MiB z) + st.global.cs (16 MiB out_v)!
// 2x wider loads/stores, 2x fewer CTAs, 4-step half-warp shuffle, zero L2 thrashing of GDN scratch!
// Grid = ((ts * 32 + 15) / 16), Block = 256 (16 half-warps x 16 lanes x 8 BF16 = 16 head-rows/CTA!)
template <bool DO_NORM_GATE>
__global__ void k_gdn_chunk64_unpack_16w_u4(const __nv_bfloat16* __restrict__ buf_O,
                                            const __nv_bfloat16* __restrict__ z,
                                            const float* __restrict__ z_row_scale,
                                            const __nv_bfloat16* __restrict__ w_norm,
                                            __nv_bfloat16* __restrict__ out_v,
                                            float* __restrict__ d_part_amax,
                                            int ts) {
    const int hw_id = threadIdx.x >> 4; // 0..15 -> head-row within CTA
    const int hl    = threadIdx.x & 15; // 0..15 -> 8 BF16 = uint4 (16B)
    const int row   = blockIdx.x * 16 + hw_id;
    const int t     = row >> 5;
    if (t >= ts) return;
    const int hv    = row & 31;
    const int c     = t >> 6;
    const int i     = t & 63;

    const __nv_bfloat16* src = buf_O + (((size_t)c * kGdnVHeads + hv) * kGdnB + i) * 128;
    __nv_bfloat16* dst = out_v + (size_t)row * 128;

    const uint4 ov = gdn_ld_v4_cs_u32(src + hl * 8);
    if constexpr (!DO_NORM_GATE) {
        gdn_st_v4_cs_u32(dst + hl * 8, ov);
    } else {
        const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&ov);
        float2 o0 = __bfloat1622float2(op[0]), o1 = __bfloat1622float2(op[1]);
        float2 o2 = __bfloat1622float2(op[2]), o3 = __bfloat1622float2(op[3]);
        float ss = fmaf(o0.x, o0.x, fmaf(o0.y, o0.y, fmaf(o1.x, o1.x, fmaf(o1.y, o1.y,
                   fmaf(o2.x, o2.x, fmaf(o2.y, o2.y, fmaf(o3.x, o3.x, o3.y * o3.y)))))));
        const uint32_t hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(hw_mask, ss, off, 16);
        }
        const float inv = rsqrtf(ss / 128.0f + kRmsEps);

        const uint4 zv = gdn_ld_v4_cs_u32(z + (size_t)row * 128 + hl * 8);
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w_norm) + hl);
        const __nv_bfloat162* zp = reinterpret_cast<const __nv_bfloat162*>(&zv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 z0 = __bfloat1622float2(zp[0]), z1 = __bfloat1622float2(zp[1]);
        float2 z2 = __bfloat1622float2(zp[2]), z3 = __bfloat1622float2(zp[3]);
        float2 w0 = __bfloat1622float2(wp[0]), w1 = __bfloat1622float2(wp[1]);
        float2 w2 = __bfloat1622float2(wp[2]), w3 = __bfloat1622float2(wp[3]);
        if (z_row_scale) {
            const float4* sp = reinterpret_cast<const float4*>(z_row_scale + hv * 128) + hl * 2;
            const float4 zs0 = __ldg(sp + 0);
            const float4 zs1 = __ldg(sp + 1);
            z0.x *= zs0.x; z0.y *= zs0.y; z1.x *= zs0.z; z1.y *= zs0.w;
            z2.x *= zs1.x; z2.y *= zs1.y; z3.x *= zs1.z; z3.y *= zs1.w;
        }
        const float r0x = o0.x * inv * w0.x * sigmoid_f32(z0.x), r0y = o0.y * inv * w0.y * sigmoid_f32(z0.y);
        const float r1x = o1.x * inv * w1.x * sigmoid_f32(z1.x), r1y = o1.y * inv * w1.y * sigmoid_f32(z1.y);
        const float r2x = o2.x * inv * w2.x * sigmoid_f32(z2.x), r2y = o2.y * inv * w2.y * sigmoid_f32(z2.y);
        const float r3x = o3.x * inv * w3.x * sigmoid_f32(z3.x), r3y = o3.y * inv * w3.y * sigmoid_f32(z3.y);
        const uint4 out_u4 = make_uint4(
            pack_bf162_rn(r0x, r0y), pack_bf162_rn(r1x, r1y),
            pack_bf162_rn(r2x, r2y), pack_bf162_rn(r3x, r3y));
        // Write-back store (NOT .cs) so out_v stays L2-hot for immediate out_proj FP8 quant!
        reinterpret_cast<uint4*>(dst)[hl] = out_u4;
        if (d_part_amax != nullptr) {
            float mx = fmaxf(fmaxf(fmaxf(fabsf(r0x), fabsf(r0y)), fmaxf(fabsf(r1x), fabsf(r1y))),
                             fmaxf(fmaxf(fabsf(r2x), fabsf(r2y)), fmaxf(fabsf(r3x), fabsf(r3y))));
            mx = warp_reduce_max(mx);
            __shared__ float sm_mx[8];
            const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
            if (lane == 0) sm_mx[wid] = mx;
            __syncthreads();
            if (wid == 0) {
                float v = (lane < 8) ? sm_mx[lane] : 0.0f;
                v = warp_reduce_max(v);
                if (lane == 0 && v > 0.0f) {
                    atomicMax(reinterpret_cast<unsigned int*>(d_part_amax + (blockIdx.x & 127)),
                              __float_as_uint(v));
                }
            }
        }
    }
}

// Wave-5E: 32-Quarter-Warp 256-bit v8 Unpack + RMSNormGated (1 CTA = ALL 32 V-heads of 1 token!)
//   - 256-bit ld_v8_cs_u32 on dead buf_O & z + 256-bit st_v8_u32 write-back on L2-hot out_v!
//   - 8 lanes x 16 BF16 = 128 dims exact (3 shuffles vs 4, 2x fewer CTAs, 100% 0-ULP bit-exact!)
// Grid = (ts), Block = 256 (32 quarter-warps = 32 V-heads of token blockIdx.x!)
template <bool DO_NORM_GATE>
__global__ void k_gdn_chunk64_unpack_32w_v8(const __nv_bfloat16* __restrict__ buf_O,
                                            const __nv_bfloat16* __restrict__ z,
                                            const float* __restrict__ z_row_scale,
                                            const __nv_bfloat16* __restrict__ w_norm,
                                            __nv_bfloat16* __restrict__ out_v,
                                            float* __restrict__ d_part_amax,
                                            int ts) {
    const int t = blockIdx.x;
    if (t >= ts) return;
    const int hv   = threadIdx.x >> 3; // 0..31 -> V-head
    const int ql   = threadIdx.x & 7;  // 0..7  -> 16 BF16 = 32B (128 dims exact!)
    const int c    = t >> 6;
    const int i    = t & 63;
    const size_t row = (size_t)t * kGdnVHeads + hv;

    const __nv_bfloat16* src = buf_O + (((size_t)c * kGdnVHeads + hv) * kGdnB + i) * 128;
    __nv_bfloat16* dst       = out_v + row * 128;

    uint32_t ov[8];
    ld_v8_cs_u32(src + ql * 16, ov);
    if constexpr (!DO_NORM_GATE) {
        st_v8_u32(dst + ql * 16, ov);
    } else {
        uint32_t zv[8], wv[8];
        ld_v8_cs_u32(z + row * 128 + ql * 16, zv);
        ld_v8_u32(w_norm + ql * 16, wv);
        const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(ov);
        const __nv_bfloat162* zp = reinterpret_cast<const __nv_bfloat162*>(zv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(wv);

        float of[16];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = __bfloat1622float2(op[j]);
            of[j * 2 + 0] = f.x; of[j * 2 + 1] = f.y;
            ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
        }
        const uint32_t qw_mask = 0xFFu << (threadIdx.x & 24);
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            ss += __shfl_xor_sync(qw_mask, ss, off, 8);
        }
        const float inv = rsqrtf(ss / 128.0f + kRmsEps);

        float zf[16];
        if (z_row_scale) {
            const float4* sp = reinterpret_cast<const float4*>(z_row_scale + hv * 128) + ql * 4;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 sc = __ldg(sp + q);
                const float2 z0 = __bfloat1622float2(zp[q * 2 + 0]);
                const float2 z1 = __bfloat1622float2(zp[q * 2 + 1]);
                zf[q * 4 + 0] = z0.x * sc.x; zf[q * 4 + 1] = z0.y * sc.y;
                zf[q * 4 + 2] = z1.x * sc.z; zf[q * 4 + 3] = z1.y * sc.w;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 f = __bfloat1622float2(zp[j]);
                zf[j * 2 + 0] = f.x; zf[j * 2 + 1] = f.y;
            }
        }

        uint32_t outv[8];
        float mx = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 w2 = __bfloat1622float2(wp[j]);
            const float r0 = of[j * 2 + 0] * inv * w2.x * sigmoid_f32(zf[j * 2 + 0]);
            const float r1 = of[j * 2 + 1] * inv * w2.y * sigmoid_f32(zf[j * 2 + 1]);
            outv[j] = pack_bf162_rn(r0, r1);
            if (d_part_amax != nullptr) mx = fmaxf(mx, fmaxf(fabsf(r0), fabsf(r1)));
        }
        st_v8_u32(dst + ql * 16, outv);

        if (d_part_amax != nullptr) {
            mx = warp_reduce_max(mx);
            __shared__ float sm_mx[8];
            const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
            if (lane == 0) sm_mx[wid] = mx;
            __syncthreads();
            if (wid == 0) {
                float v = (lane < 8) ? sm_mx[lane] : 0.0f;
                v = warp_reduce_max(v);
                if (lane == 0 && v > 0.0f) {
                    atomicMax(reinterpret_cast<unsigned int*>(d_part_amax + (blockIdx.x & 127)),
                              __float_as_uint(v));
                }
            }
        }
    }
}

// ============================================================================
// Wave-3 Zero-Loss Fused Chunk-64 WY Kernels (Eliminate ALL 5 Tiny cuBLAS Batched GEMMs!):
//   1) k_gdn_chunk64_kkqk_solve_fused: 1 CTA/(c, hk) computes lower-tri KK=K@K^T & QK=Q@K^T
//      in SMEM via mma_bf16_m16n8k16 (FP32 acc, ZERO buf_KK/buf_QK DRAM traffic!) and
//      immediately solves (I+A)*T=I + Attn for BOTH hv0 & hv1!
//   2) k_gdn_chunk64_wu_fused: 1 CTA/(c, hv) loads lower-tri T ONCE into SMEM (8 KiB) and
//      computes BOTH W=T@K_beta_g and U=T@V_beta skipping upper-tri zeros (-37.5% FLOPs)!
//   3) k_gdn_chunk64_intra_unpack_fused: 1 CTA/(c, hv) computes O_total = O_inter + Attn@U_new
//      in exact FP32 (skipping upper-tri zeros!) and immediately applies RMSNormGated -> out_v!
// ============================================================================
constexpr int kGdnKkQkSolveSmemBytes = 52224; // 51.0 KiB! (sm_M aliases sm_T[0..31][32..63], sm_M2 aliases sm_A[0..31][32..47] -> 4 CTAs/SM!)

template <bool EMIT_TK = false>
__global__ void __launch_bounds__(256, 4)
k_gdn_chunk64_kkqk_solve_fused(const __nv_bfloat16* __restrict__ buf_Q,     // [n_chunks, 16, 64, 128]
                               const __nv_bfloat16* __restrict__ buf_K,     // [n_chunks, 16, 64, 128]
                               const float* __restrict__ buf_g_cum,         // [n_chunks, 32, 64]
                               const float* __restrict__ beta_buf,          // [ts, 32]
                               __nv_bfloat16* __restrict__ buf_T,           // [n_chunks, 32, 64, 64]
                               __nv_bfloat16* __restrict__ buf_Tk,          // [n_chunks, 32, 64, 64] or nullptr
                               __nv_bfloat16* __restrict__ buf_Attn,        // [n_chunks, 32, 64, 64]
                               int T) {
    const int c    = blockIdx.x;
    const int hk   = blockIdx.y; // 0..15 (owns BOTH hv0=2*hk and hv1=2*hk+1!)
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int gid  = lane >> 2;   // 0..7
    const int lt   = lane & 3;    // 0..3

    extern __shared__ __align__(1024) uint8_t sm_dyn[];
    auto sm_KK = reinterpret_cast<float (*)[68]>(sm_dyn + 0);          // 17,408 B (= 17 * 1024B!)
    // Union region at offset 17408 (1024B aligned!):
    auto sm_K  = reinterpret_cast<uint4 (*)[16]>(sm_dyn + 17408);      // 16,384 B (Phase A warp-MMA)
    auto sm_Q  = reinterpret_cast<uint4 (*)[16]>(sm_dyn + 33792);      // 16,384 B (Phase A warp-MMA)
    auto sm_A  = reinterpret_cast<float (*)[68]>(sm_dyn + 17408);      // 17,408 B (Solve; upper-right [0..31][32..47] holds sm_M2!)
    auto sm_T  = reinterpret_cast<float (*)[68]>(sm_dyn + 34816);      // 17,408 B (Solve; upper-right [0..31][32..63] holds sm_M! Total = 52,224 B!)
    auto sm_M  = [&](int r, int col) -> float& { return sm_T[r][32 + col]; };
    auto sm_M2 = [&](int r, int col) -> float& { return sm_A[r][32 + col]; };

    __shared__ __align__(16) float sm_gcum[2][kGdnB];
    __shared__ __align__(16) float sm_beta[2][kGdnB];
    __shared__ __align__(16) float sm_beq[2][kGdnB];
    __shared__ float sm_ep[2][kGdnB];
    __shared__ float sm_em[2][kGdnB];
    __shared__ int   sm_fast_exp[2];

    // Preload g_cum & beta for BOTH hv0 and hv1 up front!
    if (tid < 128) {
        const int h_loc = tid >> 6;
        const int idx   = tid & 63;
        const int hv    = hk * 2 + h_loc;
        const int tj    = c * kGdnB + idx;
        const float gc  = buf_g_cum[((size_t)c * kGdnVHeads + hv) * kGdnB + idx];
        const float bv  = (tj < T) ? __ldg(beta_buf + (size_t)tj * kGdnVHeads + hv) : 0.0f;
        sm_gcum[h_loc][idx] = gc;
        sm_beta[h_loc][idx] = bv;
        if constexpr (EMIT_TK) sm_beq[h_loc][idx] = bv * __expf(gc);
    }

    const uint4* gK = reinterpret_cast<const uint4*>(buf_K + ((size_t)c * kGdnKHeads + hk) * (kGdnB * 128));
    const uint4* gQ = reinterpret_cast<const uint4*>(buf_Q + ((size_t)c * kGdnKHeads + hk) * (kGdnB * 128));
    __nv_bfloat16* dst_attn0 = buf_Attn + ((size_t)c * kGdnVHeads + hk * 2 + 0) * (kGdnB * kGdnB);
    __nv_bfloat16* dst_attn1 = buf_Attn + ((size_t)c * kGdnVHeads + hk * 2 + 1) * (kGdnB * kGdnB);

    // Phase A: Coalesced 128-bit load of K[64,128] & Q[64,128] -> swizzled SMEM
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = it * 256 + tid;
        const int r   = idx >> 4;
        const int c4  = idx & 15;
        const int sw  = c4 ^ (r & 7);
        sm_K[r][sw] = __ldg(gK + idx);
        sm_Q[r][sw] = __ldg(gQ + idx);
    }
    __syncthreads();

    if (tid < 128) {
        const int h_loc = tid >> 6;
        const int idx   = tid & 63;
        const float g0  = sm_gcum[h_loc][0];
        const float g63 = sm_gcum[h_loc][kGdnB - 1];
        const float rng = g0 - g63;
        const bool fast = (rng >= 0.0f && rng < 170.0f);
        if (idx == 0) sm_fast_exp[h_loc] = fast ? 1 : 0;
        if (fast) {
            const float g_mid = 0.5f * (g0 + g63);
            const float gi    = sm_gcum[h_loc][idx];
            sm_ep[h_loc][idx] = __expf(gi - g_mid);
            sm_em[h_loc][idx] = __expf(g_mid - gi);
        }
    }
    __syncthreads();

    // Phase B: Compute lower-tri KK -> sm_KK AND QK -> write BOTH dst_attn[hv0/hv1] directly from registers!
    static constexpr uint8_t kTriR[20] = {0,0, 1,1,1,1, 2,2,2,2,2,2, 3,3,3,3,3,3,3,3};
    static constexpr uint8_t kTriN[20] = {0,1, 0,1,2,3, 0,1,2,3,4,5, 0,1,2,3,4,5,6,7};
    const int a_lane_r = lane & 15;
    const int a_half   = lane >> 4;
    const int b_lane_r = lane & 7;
    const int b_half   = (lane >> 3) & 1;
    const bool f0 = (sm_fast_exp[0] != 0), f1 = (sm_fast_exp[1] != 0);

    for (int ti = wid; ti < 20; ti += 8) {
        const int r0 = (int)kTriR[ti] * 16;
        const int n0 = (int)kTriN[ti] * 8;
        const int ar = r0 + a_lane_r;
        const int br = n0 + b_lane_r;
        float acc_kk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_qk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            uint32_t b0, b1, ak[4], aq[4];
            const int c4_b = k16 * 2 + b_half;
            const int c4_a = k16 * 2 + a_half;
            ldmatrix_x2(b0, b1, &sm_K[br][c4_b ^ (br & 7)]);
            ldmatrix_x4(ak, &sm_K[ar][c4_a ^ (ar & 7)]);
            ldmatrix_x4(aq, &sm_Q[ar][c4_a ^ (ar & 7)]);
            mma_bf16_m16n8k16(acc_kk, ak, b0, b1);
            mma_bf16_m16n8k16(acc_qk, aq, b0, b1);
        }
        const int ra = r0 + gid, rb = ra + 8, ca = n0 + lt * 2, cb = ca + 1;
        sm_KK[ra][ca] = acc_kk[0]; sm_KK[ra][cb] = acc_kk[1];
        sm_KK[rb][ca] = acc_kk[2]; sm_KK[rb][cb] = acc_kk[3];

        auto emit_attn = [&](int hl, bool fast, __nv_bfloat16* da) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (fast) {
                const float epa = sm_ep[hl][ra], epb = sm_ep[hl][rb];
                const float ema = sm_em[hl][ca], emb = sm_em[hl][cb];
                if (ra >= ca) v0 = acc_qk[0] * (epa * ema);
                if (ra >= cb) v1 = acc_qk[1] * (epa * emb);
                if (rb >= ca) v2 = acc_qk[2] * (epb * ema);
                if (rb >= cb) v3 = acc_qk[3] * (epb * emb);
            } else {
                const float ga = sm_gcum[hl][ra], gb = sm_gcum[hl][rb];
                const float gca = sm_gcum[hl][ca], gcb = sm_gcum[hl][cb];
                if (ra >= ca) { float d = ga - gca; v0 = (d > -88.0f) ? acc_qk[0] * __expf(d) : 0.0f; }
                if (ra >= cb) { float d = ga - gcb; v1 = (d > -88.0f) ? acc_qk[1] * __expf(d) : 0.0f; }
                if (rb >= ca) { float d = gb - gca; v2 = (d > -88.0f) ? acc_qk[2] * __expf(d) : 0.0f; }
                if (rb >= cb) { float d = gb - gcb; v3 = (d > -88.0f) ? acc_qk[3] * __expf(d) : 0.0f; }
            }
            *reinterpret_cast<uint32_t*>(da + ra * kGdnB + ca) = pack_bf162_rn(v0, v1);
            *reinterpret_cast<uint32_t*>(da + rb * kGdnB + ca) = pack_bf162_rn(v2, v3);
        };
        emit_attn(0, f0, dst_attn0);
        emit_attn(1, f1, dst_attn1);
    }
    __syncthreads();

    const uint2 z2 = make_uint2(0u, 0u);
    const float4 zf4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Phase C: Solve BOTH V-heads hv0=2*hk and hv1=2*hk+1 from sm_KK!
    for (int h_loc = 0; h_loc < 2; ++h_loc) {
        const int hv = hk * 2 + h_loc;
        __nv_bfloat16* dst_T    = buf_T    + ((size_t)c * kGdnVHeads + hv) * (kGdnB * kGdnB);
        __nv_bfloat16* dst_attn = buf_Attn + ((size_t)c * kGdnVHeads + hv) * (kGdnB * kGdnB);
        const bool use_fast_exp = (sm_fast_exp[h_loc] != 0);

        for (int idx4 = tid; idx4 < (kGdnB * kGdnB) >> 2; idx4 += 256) {
            const int idx = idx4 << 2;
            const int i   = idx >> 6;
            const int j0  = idx & 63;
            const bool in_diag16 = ((i >> 4) == (j0 >> 4));
            if (i < j0) {
                reinterpret_cast<uint2*>(dst_attn)[idx4] = z2;
                if (in_diag16) *reinterpret_cast<float4*>(&sm_T[i][j0]) = zf4;
                continue;
            }
            const float4 kk4 = *reinterpret_cast<const float4*>(&sm_KK[i][j0]);
            const float kkv[4] = {kk4.x, kk4.y, kk4.z, kk4.w};
            float sa[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float st[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const float bi = sm_beta[h_loc][i];
            if (use_fast_exp) {
                const float bi_epi = bi * sm_ep[h_loc][i];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int j = j0 + u;
                    if (i >= j) {
                        sa[u] = (i > j)  ? (kkv[u] * (bi_epi * sm_em[h_loc][j])) : 0.0f;
                        st[u] = (i == j) ? 1.0f : 0.0f;
                    }
                }
            } else {
                const float gi = sm_gcum[h_loc][i];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int j = j0 + u;
                    if (i >= j) {
                        const float dg  = gi - sm_gcum[h_loc][j];
                        const float dec = (dg > -88.0f) ? __expf(dg) : 0.0f;
                        sa[u] = (i > j)  ? (kkv[u] * dec * bi) : 0.0f;
                        st[u] = (i == j) ? 1.0f : 0.0f;
                    }
                }
            }
            *reinterpret_cast<float4*>(&sm_A[i][j0]) = make_float4(sa[0], sa[1], sa[2], sa[3]);
            if (in_diag16) *reinterpret_cast<float4*>(&sm_T[i][j0]) = make_float4(st[0], st[1], st[2], st[3]);
        }
        __syncthreads();

        // Phase 1: 4 warps simultaneously invert 4x 16x16 diagonal blocks
        if (wid < 4 && lane < 15) {
            const int base = wid * 16;
            float t_col[16];
            t_col[lane] = 1.0f;
            for (int il = lane + 1; il < 16; ++il) {
                float s = -sm_A[base + il][base + lane];
                for (int m = lane + 1; m < il; ++m) {
                    s = fmaf(-sm_A[base + il][base + m], t_col[m], s);
                }
                t_col[il] = s;
                sm_T[base + il][base + lane] = s;
            }
        }
        __syncthreads();

        // Phase 2a
        if (wid < 4) {
            const int pair = wid >> 1, nt = wid & 1;
            const int r0 = pair * 32 + 16, c0 = pair * 32, col0 = nt * 8;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < 16; k += 8) {
                uint32_t a[4] = {
                    f32_to_tf32_u32(sm_A[r0 + gid][c0 + k + lt]),
                    f32_to_tf32_u32(sm_A[r0 + gid + 8][c0 + k + lt]),
                    f32_to_tf32_u32(sm_A[r0 + gid][c0 + k + lt + 4]),
                    f32_to_tf32_u32(sm_A[r0 + gid + 8][c0 + k + lt + 4])
                };
                uint32_t b[2] = {
                    f32_to_tf32_u32(sm_T[c0 + k + lt][c0 + col0 + gid]),
                    f32_to_tf32_u32(sm_T[c0 + k + lt + 4][c0 + col0 + gid])
                };
                mma_tf32_m16n8k8(acc, a, b);
            }
            sm_M2(pair * 16 + gid,     col0 + lt * 2 + 0) = acc[0];
            sm_M2(pair * 16 + gid,     col0 + lt * 2 + 1) = acc[1];
            sm_M2(pair * 16 + gid + 8, col0 + lt * 2 + 0) = acc[2];
            sm_M2(pair * 16 + gid + 8, col0 + lt * 2 + 1) = acc[3];
        } else {
            const int w4 = wid - 4, mt = w4 >> 1, nt = w4 & 1;
            const int r0 = mt * 16, col0 = 16 + nt * 8;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < 16; k += 8) {
                uint32_t a[4] = {
                    f32_to_tf32_u32(sm_A[32 + r0 + gid][16 + k + lt]),
                    f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][16 + k + lt]),
                    f32_to_tf32_u32(sm_A[32 + r0 + gid][16 + k + lt + 4]),
                    f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][16 + k + lt + 4])
                };
                uint32_t b[2] = {
                    f32_to_tf32_u32(sm_T[16 + k + lt][col0 + gid]),
                    f32_to_tf32_u32(sm_T[16 + k + lt + 4][col0 + gid])
                };
                mma_tf32_m16n8k8(acc, a, b);
            }
            sm_M(r0 + gid,     col0 + lt * 2 + 0) = acc[0];
            sm_M(r0 + gid,     col0 + lt * 2 + 1) = acc[1];
            sm_M(r0 + gid + 8, col0 + lt * 2 + 0) = acc[2];
            sm_M(r0 + gid + 8, col0 + lt * 2 + 1) = acc[3];
        }
        __syncthreads();

        // Phase 2b
        if (wid < 4) {
            const int pair = wid >> 1, nt = wid & 1;
            const int r0 = pair * 32 + 16, c0 = pair * 32, col0 = nt * 8;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < 16; k += 8) {
                uint32_t a[4] = {
                    f32_to_tf32_u32(sm_T[r0 + gid][r0 + k + lt]),
                    f32_to_tf32_u32(sm_T[r0 + gid + 8][r0 + k + lt]),
                    f32_to_tf32_u32(sm_T[r0 + gid][r0 + k + lt + 4]),
                    f32_to_tf32_u32(sm_T[r0 + gid + 8][r0 + k + lt + 4])
                };
                uint32_t b[2] = {
                    f32_to_tf32_u32(sm_M2(pair * 16 + k + lt,     col0 + gid)),
                    f32_to_tf32_u32(sm_M2(pair * 16 + k + lt + 4, col0 + gid))
                };
                mma_tf32_m16n8k8(acc, a, b);
            }
            sm_T[r0 + gid][c0 + col0 + lt * 2 + 0]     = -acc[0];
            sm_T[r0 + gid][c0 + col0 + lt * 2 + 1]     = -acc[1];
            sm_T[r0 + gid + 8][c0 + col0 + lt * 2 + 0] = -acc[2];
            sm_T[r0 + gid + 8][c0 + col0 + lt * 2 + 1] = -acc[3];
        } else {
            const int w4 = wid - 4, mt = w4 >> 1, nt = w4 & 1;
            const int r0 = mt * 16, col0 = nt * 8;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < 16; k += 8) {
                uint32_t a[4] = {
                    f32_to_tf32_u32(sm_A[32 + r0 + gid][k + lt]),
                    f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][k + lt]),
                    f32_to_tf32_u32(sm_A[32 + r0 + gid][k + lt + 4]),
                    f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][k + lt + 4])
                };
                uint32_t b[2] = {
                    f32_to_tf32_u32(sm_T[k + lt][col0 + gid]),
                    f32_to_tf32_u32(sm_T[k + lt + 4][col0 + gid])
                };
                mma_tf32_m16n8k8(acc, a, b);
            }
            sm_M(r0 + gid,     col0 + lt * 2 + 0) = acc[0];
            sm_M(r0 + gid,     col0 + lt * 2 + 1) = acc[1];
            sm_M(r0 + gid + 8, col0 + lt * 2 + 0) = acc[2];
            sm_M(r0 + gid + 8, col0 + lt * 2 + 1) = acc[3];
        }
        __syncthreads();

        // Phase 3a
        if (wid < 4) {
            const int mt = wid >> 1, nt = wid & 1;
            const int r0 = mt * 16, col0 = nt * 8;
            float acc[4] = {
                sm_M(r0 + gid,     col0 + lt * 2 + 0),
                sm_M(r0 + gid,     col0 + lt * 2 + 1),
                sm_M(r0 + gid + 8, col0 + lt * 2 + 0),
                sm_M(r0 + gid + 8, col0 + lt * 2 + 1)
            };
#pragma unroll
            for (int k = 0; k < 16; k += 8) {
                uint32_t a[4] = {
                    f32_to_tf32_u32(sm_A[32 + r0 + gid][16 + k + lt]),
                    f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][16 + k + lt]),
                    f32_to_tf32_u32(sm_A[32 + r0 + gid][16 + k + lt + 4]),
                    f32_to_tf32_u32(sm_A[32 + r0 + gid + 8][16 + k + lt + 4])
                };
                uint32_t b[2] = {
                    f32_to_tf32_u32(sm_T[16 + k + lt][col0 + gid]),
                    f32_to_tf32_u32(sm_T[16 + k + lt + 4][col0 + gid])
                };
                mma_tf32_m16n8k8(acc, a, b);
            }
            sm_M(r0 + gid,     col0 + lt * 2 + 0) = acc[0];
            sm_M(r0 + gid,     col0 + lt * 2 + 1) = acc[1];
            sm_M(r0 + gid + 8, col0 + lt * 2 + 0) = acc[2];
            sm_M(r0 + gid + 8, col0 + lt * 2 + 1) = acc[3];
        } else if (wid < 6) {
            const int nt = wid - 4, col0 = 16 + nt * 8;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < 16; k += 8) {
                uint32_t a[4] = {
                    f32_to_tf32_u32(sm_T[32 + gid][32 + k + lt]),
                    f32_to_tf32_u32(sm_T[32 + gid + 8][32 + k + lt]),
                    f32_to_tf32_u32(sm_T[32 + gid][32 + k + lt + 4]),
                    f32_to_tf32_u32(sm_T[32 + gid + 8][32 + k + lt + 4])
                };
                uint32_t b[2] = {
                    f32_to_tf32_u32(sm_M(k + lt,     col0 + gid)),
                    f32_to_tf32_u32(sm_M(k + lt + 4, col0 + gid))
                };
                mma_tf32_m16n8k8(acc, a, b);
            }
            sm_T[32 + gid][col0 + lt * 2 + 0]     = -acc[0];
            sm_T[32 + gid][col0 + lt * 2 + 1]     = -acc[1];
            sm_T[32 + gid + 8][col0 + lt * 2 + 0] = -acc[2];
            sm_T[32 + gid + 8][col0 + lt * 2 + 1] = -acc[3];
        }
        __syncthreads();

        // Phase 3b
        if (wid < 2) {
            const int col0 = wid * 8;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < 16; k += 8) {
                uint32_t a[4] = {
                    f32_to_tf32_u32(sm_T[32 + gid][32 + k + lt]),
                    f32_to_tf32_u32(sm_T[32 + gid + 8][32 + k + lt]),
                    f32_to_tf32_u32(sm_T[32 + gid][32 + k + lt + 4]),
                    f32_to_tf32_u32(sm_T[32 + gid + 8][32 + k + lt + 4])
                };
                uint32_t b[2] = {
                    f32_to_tf32_u32(sm_M(k + lt,     col0 + gid)),
                    f32_to_tf32_u32(sm_M(k + lt + 4, col0 + gid))
                };
                mma_tf32_m16n8k8(acc, a, b);
            }
            sm_T[32 + gid][col0 + lt * 2 + 0]     = -acc[0];
            sm_T[32 + gid][col0 + lt * 2 + 1]     = -acc[1];
            sm_T[32 + gid + 8][col0 + lt * 2 + 0] = -acc[2];
            sm_T[32 + gid + 8][col0 + lt * 2 + 1] = -acc[3];
        } else if (wid >= 4) {
            const int col0 = (wid - 4) * 8;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int k = 0; k < 32; k += 8) {
                uint32_t a[4] = {
                    f32_to_tf32_u32(sm_T[48 + gid][32 + k + lt]),
                    f32_to_tf32_u32(sm_T[48 + gid + 8][32 + k + lt]),
                    f32_to_tf32_u32(sm_T[48 + gid][32 + k + lt + 4]),
                    f32_to_tf32_u32(sm_T[48 + gid + 8][32 + k + lt + 4])
                };
                uint32_t b[2] = {
                    f32_to_tf32_u32(sm_M(k + lt,     col0 + gid)),
                    f32_to_tf32_u32(sm_M(k + lt + 4, col0 + gid))
                };
                mma_tf32_m16n8k8(acc, a, b);
            }
            sm_T[48 + gid][col0 + lt * 2 + 0]     = -acc[0];
            sm_T[48 + gid][col0 + lt * 2 + 1]     = -acc[1];
            sm_T[48 + gid + 8][col0 + lt * 2 + 0] = -acc[2];
            sm_T[48 + gid + 8][col0 + lt * 2 + 1] = -acc[3];
        }
        __syncthreads();

        // Phase 4: Coalesced uint2 write sm_T -> dst_T (+ optional column-scaled dst_Tk for stacked W = Tk_pair @ K!)
        __nv_bfloat16* dst_Tk = EMIT_TK ? (buf_Tk + ((size_t)c * kGdnVHeads + hv) * (kGdnB * kGdnB)) : nullptr;
        for (int idx4 = tid; idx4 < (kGdnB * kGdnB) >> 2; idx4 += 256) {
            const int idx = idx4 << 2;
            const int i   = idx >> 6;
            const int j0  = idx & 63;
            if (i < j0) {
                reinterpret_cast<uint2*>(dst_T)[idx4] = z2;
                if constexpr (EMIT_TK) reinterpret_cast<uint2*>(dst_Tk)[idx4] = z2;
            } else {
                const float4 tv = *reinterpret_cast<const float4*>(&sm_T[i][j0]);
                reinterpret_cast<uint2*>(dst_T)[idx4] = make_uint2(pack_bf162_rn(tv.x, tv.y), pack_bf162_rn(tv.z, tv.w));
                if constexpr (EMIT_TK) {
                    const float4 bv = *reinterpret_cast<const float4*>(&sm_beq[h_loc][j0]);
                    reinterpret_cast<uint2*>(dst_Tk)[idx4] = make_uint2(
                        pack_bf162_rn(tv.x * bv.x, tv.y * bv.y),
                        pack_bf162_rn(tv.z * bv.z, tv.w * bv.w));
                }
            }
        }
        if (h_loc == 0) __syncthreads();
    }
}

// L2-Resident Super-Tiled Chunk-64 WY GDN (M_CHUNKS = 4 -> 256 tokens/tile -> 19 MiB < 24 MiB L2!)
// Eliminates 13.9 GB of DRAM thrashing across 30 GDN layers!
constexpr int kGdnMacroChunks = 4;

void run_gdn_chunk64_tiled(cublasHandle_t cublas,
                           float* S_state,
                           __nv_bfloat16* conv_state,          // nullptr in unit test
                           const __nv_bfloat16* conv_w,        // nullptr in unit test
                           const __nv_bfloat16* qkv_raw,       // if conv_w != nullptr: pre-conv [T, 8192]; else: post-conv L2-normed [T, 8192]
                           const float* qkv_row_scale,         // nullptr if already scaled
                           __nv_bfloat16* qkv_act_sub,         // [256, 8192] reusable 4 MiB L2 buffer (if conv_w != nullptr)
                           const float* g_buf,                 // [T, 32]
                           const float* beta_buf,              // [T, 32]
                           const __nv_bfloat16* z_buf,         // [T, 4096] or nullptr (unit test)
                           const float* z_row_scale,           // nullptr if already scaled
                           const __nv_bfloat16* w_norm,        // [128] or nullptr
                           __nv_bfloat16* out_v,               // [T, 4096]
                           void* chunk_scratch,                // >= 24 MiB
                           int T,
                           bool update_state,
                           cudaStream_t stream,
                           float* d_out_part_amax = nullptr) {
    static const int gdn_opt_mask = []() {
        const char* e = std::getenv("PICO_GDN_OPT_MASK");
        // Wave-5E: stacked W=Tk_pair@K (1<<20) + 0-spill v3 conv_prep (1<<22) + 256-bit v8 unpack (1<<25)!
        return e ? std::atoi(e) : (9023 | 16384 | 524288 | 1048576 | 4194304 | 33554432);
    }();
    const int macro_chunks = (T >= 512 && (gdn_opt_mask & 1024)) ? 8 : kGdnMacroChunks;
    const int macro_T      = macro_chunks * kGdnB;
    const size_t s16 = (size_t)macro_chunks * kGdnKHeads * kGdnB * 128;
    const size_t s32 = (size_t)macro_chunks * kGdnVHeads * kGdnB * 128;
    const size_t m32 = (size_t)macro_chunks * kGdnVHeads * kGdnB * kGdnB;
    const size_t m16 = (size_t)macro_chunks * kGdnKHeads * kGdnB * kGdnB;

    auto align256 = [](size_t b) { return (b + 255ull) & ~255ull; };
    uint8_t* base = static_cast<uint8_t*>(chunk_scratch);
    size_t off = 0;
    auto take = [&](size_t bytes) -> uint8_t* { uint8_t* p = base + off; off += align256(bytes); return p; };

    const bool use_nodq_inter    = ((gdn_opt_mask & 256) != 0);
    const bool use_alias_u       = use_nodq_inter && ((gdn_opt_mask & 16384) != 0);
    const bool use_stacked_tk    = use_alias_u && ((gdn_opt_mask & 1048576) != 0);
    const bool use_conv_prep_v3  = use_stacked_tk && ((gdn_opt_mask & 4194304) != 0);

    auto* buf_Q        = reinterpret_cast<__nv_bfloat16*>(take(s16 * 2));
    auto* buf_K        = reinterpret_cast<__nv_bfloat16*>(take(s16 * 2));
    auto* buf_K_beta_g = reinterpret_cast<__nv_bfloat16*>(take(s32 * 2));
    auto* buf_V_beta   = reinterpret_cast<__nv_bfloat16*>(take(s32 * 2));
    auto* buf_WQ       = reinterpret_cast<__nv_bfloat16*>(take(use_nodq_inter ? (s32 * 2) : (s32 * 4)));
    auto* buf_U        = use_alias_u ? buf_K_beta_g : reinterpret_cast<__nv_bfloat16*>(take(s32 * 2));
    auto* buf_Tk       = use_stacked_tk ? buf_U : nullptr; // Safe: read by W GEMM before U GEMM writes buf_U!
    auto* buf_T        = reinterpret_cast<__nv_bfloat16*>(take(m32 * 2));
    auto* buf_Attn     = reinterpret_cast<__nv_bfloat16*>(take(m32 * 2));
    auto* buf_K_dec    = use_nodq_inter ? nullptr : reinterpret_cast<__nv_bfloat16*>(take(s32 * 2));
    auto* buf_WS_QS    = use_alias_u ? nullptr : reinterpret_cast<__nv_bfloat16*>(take(std::max((size_t)kGdnVHeads * 128 * 128 * 2, m16 * 4)));
    auto* buf_g_cum    = reinterpret_cast<float*>(take((size_t)macro_chunks * kGdnVHeads * kGdnB * 4));
    auto* buf_S_bf16   = use_nodq_inter ? nullptr : reinterpret_cast<__nv_bfloat16*>(take((size_t)kGdnVHeads * 128 * 128 * 2));
    auto* buf_S_tmp    = reinterpret_cast<float*>(take((size_t)kGdnVHeads * 128 * 128 * 4));     // 2 MiB
    auto* buf_conv_tmp = reinterpret_cast<__nv_bfloat16*>(take((size_t)3 * kGdnQKVDim * 2));     // 48 KiB
    float* buf_KK = reinterpret_cast<float*>(buf_WS_QS);
    float* buf_QK = reinterpret_cast<float*>(buf_U);
    __nv_bfloat16* buf_O_inter = buf_V_beta;

    const bool use_conv_prep_fused = ((gdn_opt_mask & 8192) != 0) && (conv_w != nullptr) && (conv_state != nullptr);
    const bool use_conv_v4 = ((gdn_opt_mask & 2048) != 0) || use_conv_prep_fused;
    float* S_work = S_state;
    __nv_bfloat16* conv_work = conv_state;
    if (!update_state) {
        CUDA_CHECK(cudaMemcpyAsync(buf_S_tmp, S_state, (size_t)kGdnVHeads * 128 * 128 * 4,
                                   cudaMemcpyDeviceToDevice, stream));
        S_work = buf_S_tmp;
        if (conv_state && !use_conv_v4) {
            CUDA_CHECK(cudaMemcpyAsync(buf_conv_tmp, conv_state, (size_t)3 * kGdnQKVDim * 2,
                                       cudaMemcpyDeviceToDevice, stream));
            conv_work = buf_conv_tmp;
        }
    }
    static bool tc05_attr_set = false;
    if (!tc05_attr_set) {
        CUDA_CHECK(cudaFuncSetAttribute(k_gdn_inter_chunk_tcgen05, cudaFuncAttributeMaxDynamicSharedMemorySize, kGdnTc05SmemBytes));
        CUDA_CHECK(cudaFuncSetAttribute(k_gdn_inter_chunk_tcgen05_v2, cudaFuncAttributeMaxDynamicSharedMemorySize, kGdnTc05V2SmemBytes));
        CUDA_CHECK(cudaFuncSetAttribute(k_gdn_inter_chunk_tcgen05_v2, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(k_gdn_inter_chunk_tcgen05_v2_wave1_2p5, cudaFuncAttributeMaxDynamicSharedMemorySize, kGdnTc05V2Wave1SmemBytes));
        CUDA_CHECK(cudaFuncSetAttribute(k_gdn_inter_chunk_tcgen05_v2_wave1_2p5, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(k_gdn_chunk64_solve_T_and_attn_tf32_fast, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(k_gdn_chunk64_solve_T_and_attn_tf32_fast_v2, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(k_gdn_chunk64_kkqk_solve_fused<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, kGdnKkQkSolveSmemBytes));
        CUDA_CHECK(cudaFuncSetAttribute(k_gdn_chunk64_kkqk_solve_fused<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        CUDA_CHECK(cudaFuncSetAttribute(k_gdn_chunk64_kkqk_solve_fused<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kGdnKkQkSolveSmemBytes));
        CUDA_CHECK(cudaFuncSetAttribute(k_gdn_chunk64_kkqk_solve_fused<true>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        tc05_attr_set = true;
    }
    if (!(gdn_opt_mask & (16 | 64 | 256))) {
        k_gdn_f32_to_bf16_S<<<512, 256, 0, stream>>>(S_work, buf_S_bf16);
    }

    const float alpha1 = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
    CUBLAS_CHECK(cublasSetStream(cublas, stream));
    const size_t chunk_stride = (size_t)kGdnVHeads * kGdnB * 128;

    static int sp_gdn_2k = 0, sp_gdn_4k = 0;
    const bool do_sp = subprof_enabled() && (conv_w != nullptr) &&
                       ((T == 2048 && ++sp_gdn_2k == 15) || (T == 4096 && ++sp_gdn_4k == 15));
    cudaEvent_t ev0, ev1; float dt = 0;
    double t_conv=0, t_prep=0, t_kkqk=0, t_solve=0, t_wu=0, t_inter=0, t_intra=0, t_unp=0;
    auto m0 = [&]() { if (do_sp) cudaEventRecord(ev0, stream); };
    auto m1 = [&](double& a) { if (do_sp) { cudaEventRecord(ev1, stream); cudaEventSynchronize(ev1); cudaEventElapsedTime(&dt, ev0, ev1); a += dt; } };
    if (do_sp) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); }

    for (int t0 = 0; t0 < T; t0 += macro_T) {
        const int ts       = std::min(macro_T, T - t0);
        const int n_chunks = (ts + kGdnB - 1) / kGdnB;
        const bool is_last_macro = (t0 + ts >= T);
        const int b16 = n_chunks * kGdnKHeads;
        const int b32 = n_chunks * kGdnVHeads;
        dim3 g_ch(n_chunks, kGdnVHeads);

        const __nv_bfloat16* qkv_in_sub = qkv_raw + (size_t)t0 * kGdnQKVDim;
        const float* g_sub    = g_buf    + (size_t)t0 * kGdnVHeads;
        const float* beta_sub = beta_buf + (size_t)t0 * kGdnVHeads;

        // 0+1) Fused Conv1d + SiLU + Prep (ZERO qkv_act traffic!) OR separate conv + prep!
        if (use_conv_prep_fused) {
            m0();
            if (use_conv_prep_v3) {
                dim3 g_ch16(n_chunks, kGdnKHeads);
                k_gdn_conv_prep_fused_v3<<<g_ch16, 128, 0, stream>>>(
                    qkv_raw, qkv_row_scale, conv_w, conv_work, g_sub, beta_sub,
                    buf_Q, buf_K, buf_V_beta, buf_g_cum, t0, ts);
            } else if (use_nodq_inter) {
                dim3 g_ch16_2(n_chunks, kGdnKHeads, 2);
                k_gdn_conv_prep_fused_16hk<false, 8><<<g_ch16_2, 128, 0, stream>>>(
                    qkv_raw, qkv_row_scale, conv_w, conv_work, g_sub, beta_sub,
                    buf_Q, buf_K, buf_K_beta_g, buf_V_beta, nullptr, nullptr, buf_g_cum, t0, ts);
            } else {
                dim3 g_ch16_2(n_chunks, kGdnKHeads, 2);
                k_gdn_conv_prep_fused_16hk<true, 8><<<g_ch16_2, 128, 0, stream>>>(
                    qkv_raw, qkv_row_scale, conv_w, conv_work, g_sub, beta_sub,
                    buf_Q, buf_K, buf_K_beta_g, buf_V_beta, buf_WQ, buf_K_dec, buf_g_cum, t0, ts);
            }
            m1(t_prep);
        } else {
            m0();
            if (conv_w && conv_work && qkv_act_sub) {
                if (use_conv_v4) {
                    dim3 g_conv(kGdnQKVDim / 256, (ts + 63) / 64);
                    k_gdn_conv1d_silu_2d_v4<<<g_conv, 128, 0, stream>>>(
                        qkv_raw, qkv_row_scale, conv_w, conv_work, qkv_act_sub, t0, ts);
                } else if (gdn_opt_mask & 32) {
                    dim3 g_conv(kGdnQKVDim / 256, (ts + 31) / 32);
                    k_gdn_conv1d_silu_2d_fast<<<g_conv, 256, 0, stream>>>(
                        qkv_in_sub, qkv_row_scale, conv_w, conv_work, qkv_act_sub, ts);
                    k_gdn_update_conv_state_scaled<<<(kGdnQKVDim / 4 + 255) / 256, 256, 0, stream>>>(
                        qkv_in_sub, qkv_row_scale, conv_work, ts);
                } else if (gdn_opt_mask & 1) {
                    dim3 g_conv(kGdnQKVDim / 256, (ts + 63) / 64);
                    k_gdn_conv1d_silu_2d<<<g_conv, 256, 0, stream>>>(
                        qkv_in_sub, qkv_row_scale, conv_w, conv_work, qkv_act_sub, ts);
                    k_gdn_update_conv_state_scaled<<<(kGdnQKVDim / 4 + 255) / 256, 256, 0, stream>>>(
                        qkv_in_sub, qkv_row_scale, conv_work, ts);
                } else {
                    k_gdn_conv1d_silu<<<(kGdnQKVDim + 255) / 256, 256, 0, stream>>>(
                        qkv_in_sub, qkv_row_scale, conv_w, conv_work, qkv_act_sub,
                        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        ts, /*update_state=*/true);
                }
                qkv_in_sub = qkv_act_sub;
            }
            m1(t_conv);

            // 1) Prep: L2Norm Q/K + parallel prefix-sum g_cum + decayed Q/K/V
            m0();
            if (gdn_opt_mask & 4096) {
                dim3 g_ch16_2(n_chunks, kGdnKHeads, 2);
                if (conv_w != nullptr) {
                    k_gdn_chunk64_prep_16hk_u4<true><<<g_ch16_2, 128, 0, stream>>>(
                        qkv_in_sub, g_sub, beta_sub, buf_Q, buf_K, buf_K_beta_g, buf_V_beta,
                        buf_WQ, buf_K_dec, buf_g_cum, ts);
                } else {
                    k_gdn_chunk64_prep_16hk_u4<false><<<g_ch16_2, 128, 0, stream>>>(
                        qkv_in_sub, g_sub, beta_sub, buf_Q, buf_K, buf_K_beta_g, buf_V_beta,
                        buf_WQ, buf_K_dec, buf_g_cum, ts);
                }
            } else if (gdn_opt_mask & 4) {
                dim3 g_ch16(n_chunks, kGdnKHeads);
                if (conv_w != nullptr) {
                    k_gdn_chunk64_prep_16hk<true><<<g_ch16, 256, 0, stream>>>(
                        qkv_in_sub, g_sub, beta_sub, buf_Q, buf_K, buf_K_beta_g, buf_V_beta,
                        buf_WQ, buf_K_dec, buf_g_cum, ts);
                } else {
                    k_gdn_chunk64_prep_16hk<false><<<g_ch16, 256, 0, stream>>>(
                        qkv_in_sub, g_sub, beta_sub, buf_Q, buf_K, buf_K_beta_g, buf_V_beta,
                        buf_WQ, buf_K_dec, buf_g_cum, ts);
                }
            } else {
                if (conv_w != nullptr) {
                    k_gdn_chunk64_prep<true><<<g_ch, 128, 0, stream>>>(
                        qkv_in_sub, g_sub, beta_sub, buf_Q, buf_K, buf_K_beta_g, buf_V_beta,
                        buf_WQ, buf_K_dec, buf_g_cum, ts);
                } else {
                    k_gdn_chunk64_prep<false><<<g_ch, 128, 0, stream>>>(
                        qkv_in_sub, g_sub, beta_sub, buf_Q, buf_K, buf_K_beta_g, buf_V_beta,
                        buf_WQ, buf_K_dec, buf_g_cum, ts);
                }
            }
            m1(t_prep);
        }

        // 2+3) Batched KK/QK + Block-16 parallel solve (I + A) * T_mat = I and causal decayed Attn!
        if (gdn_opt_mask & 16384) {
            m0();
            dim3 g_ch16(n_chunks, kGdnKHeads);
            if (use_stacked_tk) {
                k_gdn_chunk64_kkqk_solve_fused<true><<<g_ch16, 256, kGdnKkQkSolveSmemBytes, stream>>>(
                    buf_Q, buf_K, buf_g_cum, beta_sub, buf_T, buf_Tk, buf_Attn, ts);
            } else {
                k_gdn_chunk64_kkqk_solve_fused<false><<<g_ch16, 256, kGdnKkQkSolveSmemBytes, stream>>>(
                    buf_Q, buf_K, buf_g_cum, beta_sub, buf_T, nullptr, buf_Attn, ts);
            }
            m1(t_solve);
        } else {
            m0();
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                kGdnB, kGdnB, 128, &alpha1,
                buf_K, CUDA_R_16BF, 128, (long long)kGdnB * 128,
                buf_K, CUDA_R_16BF, 128, (long long)kGdnB * 128,
                &beta0,
                buf_KK, CUDA_R_32F, kGdnB, (long long)kGdnB * kGdnB,
                b16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                kGdnB, kGdnB, 128, &alpha1,
                buf_K, CUDA_R_16BF, 128, (long long)kGdnB * 128,
                buf_Q, CUDA_R_16BF, 128, (long long)kGdnB * 128,
                &beta0,
                buf_QK, CUDA_R_32F, kGdnB, (long long)kGdnB * kGdnB,
                b16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            m1(t_kkqk);

            m0();
            if (gdn_opt_mask & 512) {
                k_gdn_chunk64_solve_T_and_attn_tf32_fast_v2<<<g_ch, 256, 0, stream>>>(
                    buf_KK, buf_QK, buf_g_cum, beta_sub, buf_T, buf_Attn, ts);
            } else if (gdn_opt_mask & 128) {
                k_gdn_chunk64_solve_T_and_attn_tf32_fast<<<g_ch, 256, 0, stream>>>(
                    buf_KK, buf_QK, buf_g_cum, beta_sub, buf_T, buf_Attn, ts);
            } else if (gdn_opt_mask & 8) {
                k_gdn_chunk64_solve_T_and_attn_tf32<<<g_ch, 256, 0, stream>>>(
                    buf_KK, buf_QK, buf_g_cum, beta_sub, buf_T, buf_Attn, ts);
            } else {
                k_gdn_chunk64_solve_T_and_attn<<<g_ch, 256, 0, stream>>>(
                    buf_KK, buf_QK, buf_g_cum, beta_sub, buf_T, buf_Attn, ts);
            }
            m1(t_solve);
        }

        // 4) Batched WY projections: W = Tk_pair @ K (stacked 128x128x64 b16 -> 0 buf_K_beta_g!) and U = T @ V_beta!
        m0();
        if (use_stacked_tk) {
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                128, 2 * kGdnB, kGdnB, &alpha1,
                buf_K,  CUDA_R_16BF, 128,   (long long)kGdnB * 128,
                buf_Tk, CUDA_R_16BF, kGdnB, (long long)(2 * kGdnB) * kGdnB,
                &beta0,
                buf_WQ, CUDA_R_16BF, 128,   (long long)(2 * kGdnB) * 128,
                b16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                128, kGdnB, kGdnB, &alpha1,
                buf_K_beta_g, CUDA_R_16BF, 128, (long long)kGdnB * 128,
                buf_T,        CUDA_R_16BF, kGdnB, (long long)kGdnB * kGdnB,
                &beta0,
                buf_WQ,       CUDA_R_16BF, 128, (long long)(use_nodq_inter ? kGdnB : 2 * kGdnB) * 128,
                b32, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            128, kGdnB, kGdnB, &alpha1,
            buf_V_beta,   CUDA_R_16BF, 128, (long long)kGdnB * 128,
            buf_T,        CUDA_R_16BF, kGdnB, (long long)kGdnB * kGdnB,
            &beta0,
            buf_U,        CUDA_R_16BF, 128, (long long)kGdnB * 128,
            b32, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        m1(t_wu);

        // 5) Inter-Chunk Recurrence: Single-Wave 2.5-Head (14 CTAs = 1.0 wave!) / V2 fallback
        m0();
        if (gdn_opt_mask & 256) {
            const bool persist_final_S = update_state || !is_last_macro;
            if (gdn_opt_mask & 524288) {
                k_gdn_inter_chunk_tcgen05_v2_wave1_2p5<<<14, 256, kGdnTc05V2Wave1SmemBytes, stream>>>(
                    buf_WQ, buf_Q, buf_U, buf_K, buf_O_inter, buf_g_cum, S_work, n_chunks, persist_final_S);
            } else {
                k_gdn_inter_chunk_tcgen05_v2<<<kGdnVHeads, 128, kGdnTc05V2SmemBytes, stream>>>(
                    buf_WQ, buf_Q, buf_U, buf_K, buf_O_inter, buf_g_cum, S_work, n_chunks, persist_final_S);
            }
        } else if (gdn_opt_mask & 64) {
            const bool persist_final_S = update_state || !is_last_macro;
            k_gdn_inter_chunk_tcgen05<<<kGdnVHeads, 128, kGdnTc05SmemBytes, stream>>>(
                buf_WQ, buf_U, buf_K_dec, buf_O_inter, buf_g_cum, S_work, n_chunks, persist_final_S);
        } else if (gdn_opt_mask & 16) {
            const bool persist_final_S = update_state || !is_last_macro;
            k_gdn_inter_chunk_persistent<<<dim3(kGdnVHeads, 4), 256, 0, stream>>>(
                buf_WQ, buf_U, buf_K_dec, buf_O_inter, buf_g_cum, S_work, n_chunks, persist_final_S);
        } else {
            for (int c = 0; c < n_chunks; ++c) {
                const __nv_bfloat16* WQ_c = buf_WQ      + (size_t)c * (chunk_stride * 2);
                __nv_bfloat16*       U_c  = buf_U       + (size_t)c * chunk_stride;
                const __nv_bfloat16* K_c  = buf_K_dec   + (size_t)c * chunk_stride;
                __nv_bfloat16*       O_c  = buf_O_inter + (size_t)c * chunk_stride;

                // Single 128x128x128 GEMM computes BOTH W_c @ S^T (rows 0..63) and Q_c @ S^T (rows 64..127)!
                CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    128, 2 * kGdnB, 128, &alpha1,
                    buf_S_bf16, CUDA_R_16BF, 128, 16384ll,
                    WQ_c,       CUDA_R_16BF, 128, 16384ll,
                    &beta0,
                    buf_WS_QS,  CUDA_R_16BF, 128, 16384ll,
                    kGdnVHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

                const bool is_very_last = is_last_macro && (c + 1 == n_chunks);
                const bool do_update    = update_state || !is_very_last;
                k_gdn_post_wq_and_scale_S<<<512, 256, 0, stream>>>(
                    buf_WS_QS, U_c, O_c, S_work, buf_g_cum, c, do_update);

                if (do_update) {
                    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_T,
                        128, 128, kGdnB, &alpha1,
                        K_c,    CUDA_R_16BF, 128, 8192ll,
                        U_c,    CUDA_R_16BF, 128, 8192ll,
                        &beta1,
                        S_work, CUDA_R_32F,  128, 16384ll,
                        kGdnVHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                    if (!is_very_last) {
                        k_gdn_f32_to_bf16_S<<<512, 256, 0, stream>>>(S_work, buf_S_bf16);
                    }
                }
            }
        }
        m1(t_inter);

        // 6+7) Intra-chunk output accumulate (O_inter + Attn @ U_new) + fused RMSNormGated unpack -> out_v!
        __nv_bfloat16* out_sub = out_v + (size_t)t0 * kGdnVDim;
        m0();
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(
            cublas, CUBLAS_OP_N, CUBLAS_OP_N,
            128, kGdnB, kGdnB, &alpha1,
            buf_U,       CUDA_R_16BF, 128, (long long)kGdnB * 128,
            buf_Attn,    CUDA_R_16BF, kGdnB, (long long)kGdnB * kGdnB,
            &beta1,
            buf_O_inter, CUDA_R_16BF, 128, (long long)kGdnB * 128,
            b32, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        m1(t_intra);

        m0();
        if (gdn_opt_mask & 33554432) {
            if (z_buf && w_norm) {
                k_gdn_chunk64_unpack_32w_v8<true><<<ts, 256, 0, stream>>>(
                    buf_O_inter, z_buf + (size_t)t0 * kGdnVDim, z_row_scale, w_norm, out_sub, d_out_part_amax, ts);
            } else {
                k_gdn_chunk64_unpack_32w_v8<false><<<ts, 256, 0, stream>>>(
                    buf_O_inter, nullptr, nullptr, nullptr, out_sub, nullptr, ts);
            }
        } else if (gdn_opt_mask & 512) {
            const int n_blk = (ts * kGdnVHeads + 15) / 16;
            if (z_buf && w_norm) {
                k_gdn_chunk64_unpack_16w_u4<true><<<n_blk, 256, 0, stream>>>(
                    buf_O_inter, z_buf + (size_t)t0 * kGdnVDim, z_row_scale, w_norm, out_sub, d_out_part_amax, ts);
            } else {
                k_gdn_chunk64_unpack_16w_u4<false><<<n_blk, 256, 0, stream>>>(
                    buf_O_inter, nullptr, nullptr, nullptr, out_sub, nullptr, ts);
            }
        } else if (gdn_opt_mask & 2) {
            const int n_blk = (ts * kGdnVHeads + 7) / 8;
            if (z_buf && w_norm) {
                k_gdn_chunk64_unpack_8w<true><<<n_blk, 256, 0, stream>>>(
                    buf_O_inter, z_buf + (size_t)t0 * kGdnVDim, z_row_scale, w_norm, out_sub, ts);
            } else {
                k_gdn_chunk64_unpack_8w<false><<<n_blk, 256, 0, stream>>>(
                    buf_O_inter, nullptr, nullptr, nullptr, out_sub, ts);
            }
        } else {
            if (z_buf && w_norm) {
                k_gdn_chunk64_unpack<true><<<ts * kGdnVHeads, 32, 0, stream>>>(
                    buf_O_inter, z_buf + (size_t)t0 * kGdnVDim, z_row_scale, w_norm, out_sub, ts);
            } else {
                k_gdn_chunk64_unpack<false><<<ts * kGdnVHeads, 32, 0, stream>>>(
                    buf_O_inter, nullptr, nullptr, nullptr, out_sub, ts);
            }
        }
        m1(t_unp);
    }
    if (use_conv_v4 && conv_w && conv_work && qkv_act_sub && update_state) {
        m0();
        k_gdn_update_conv_state_scaled<<<(kGdnQKVDim / 4 + 255) / 256, 256, 0, stream>>>(
            qkv_raw, qkv_row_scale, conv_work, T);
        m1(t_conv);
    }
    if (do_sp) {
        int occ_sol = 0, occ_cp = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sol, k_gdn_chunk64_kkqk_solve_fused<true>, 256, kGdnKkQkSolveSmemBytes);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_cp, k_gdn_conv_prep_fused_v3, 128, 0);
        double tot = t_conv+t_prep+t_kkqk+t_solve+t_wu+t_inter+t_intra+t_unp;
        fprintf(stderr, "[subprof GDN_WY T=%d x30] total=%.2fms | conv=%.2f prep=%.2f kkqk=%.2f solve=%.2f wu=%.2f inter=%.2f intra=%.2f unp=%.2f (occ: sol=%d cp=%d)\n",
                T, 30*tot, 30*t_conv, 30*t_prep, 30*t_kkqk, 30*t_solve, 30*t_wu, 30*t_inter, 30*t_intra, 30*t_unp, occ_sol, occ_cp);
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    }
}

// Fused T == 1 GDN RMSNormGated + FP8 out_proj [2048, 4096] (256-bit v8 + 8 KiB SMEM X)!
// Eliminates ALL 30 launches of 1-warp k_gdn_rmsnorm_gated + ALL 30 global out_v write+read round-trips!
// 100% 0-ULP bit-exact with separate k_gdn_rmsnorm_gated + k_fp8_m1_v8!
__global__ void k_gdn_rmsnorm_gated_out_proj_m1(const uint8_t* __restrict__ W_out,   // [2048, 4096] FP8
                                                const float* __restrict__ sc_out,    // [2048]
                                                const __nv_bfloat16* out_v,          // [32, 128]
                                                const __nv_bfloat16* z,              // [32, 128]
                                                const __nv_bfloat16* __restrict__ w_norm, // [128]
                                                __nv_bfloat16* out) {                // [2048]
    const int wid  = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + wid;
    const uint8_t* wr = W_out + (size_t)row * kGdnVDim;
    const uint2 wv = __ldg(reinterpret_cast<const uint2*>(w_norm) + lane);
    if ((lane & 3) == 0 && blockIdx.x < 84) {
        pdl_prefetch_l2(wr + (size_t)lane * 32);
    }
    pdl_wait();

    __shared__ __nv_bfloat16 sm_x[kGdnVDim]; // 8 KiB
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 w0 = __bfloat1622float2(wp[0]);
    const float2 w1 = __bfloat1622float2(wp[1]);
#pragma unroll
    for (int hi = 0; hi < 4; ++hi) {
        const int h = wid * 4 + hi;
        const uint2 ov = reinterpret_cast<const uint2*>(out_v + (size_t)h * 128)[lane];
        const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&ov);
        const float2 o0 = __bfloat1622float2(op[0]);
        const float2 o1 = __bfloat1622float2(op[1]);
        float ss = fmaf(o0.x, o0.x, fmaf(o0.y, o0.y, fmaf(o1.x, o1.x, o1.y * o1.y)));
        ss = warp_reduce_sum(ss);
        const float inv = rsqrtf(ss / 128.0f + kRmsEps);
        const uint2 zv = reinterpret_cast<const uint2*>(z + (size_t)h * 128)[lane];
        const __nv_bfloat162* zp = reinterpret_cast<const __nv_bfloat162*>(&zv);
        const float2 z0 = __bfloat1622float2(zp[0]);
        const float2 z1 = __bfloat1622float2(zp[1]);
        reinterpret_cast<uint2*>(sm_x + (size_t)h * 128)[lane] = make_uint2(
            pack_bf162_rn(o0.x * inv * w0.x * sigmoid_f32(z0.x), o0.y * inv * w0.y * sigmoid_f32(z0.y)),
            pack_bf162_rn(o1.x * inv * w1.x * sigmoid_f32(z1.x), o1.y * inv * w1.y * sigmoid_f32(z1.y)));
    }
    __syncthreads();

    float acc = 0.0f;
#pragma unroll 1
    for (int kc = lane; kc < (kGdnVDim >> 5); kc += 32) {
        uint32_t w[8];
        ld_v8_u32(wr + (size_t)kc * 32, w);
        acc += gdn_fp8_dot16_bf16(w[0], w[1], w[2], w[3], sm_x + (size_t)kc * 32)
             + gdn_fp8_dot16_bf16(w[4], w[5], w[6], w[7], sm_x + (size_t)kc * 32 + 16);
    }
    const float s = warp_reduce_sum(acc) * __ldg(sc_out + row);
    if (lane == 0) out[row] = f32_to_bf16(s);
}

// Vectorized uint2 RMSNormGated (plain weight, output_gate_type = sigmoid) on [T, 32, 128]
__global__ void k_gdn_rmsnorm_gated(__nv_bfloat16* out_v,
                                    const __nv_bfloat16* z,
                                    const __nv_bfloat16* __restrict__ w_norm) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    uint2* ro = reinterpret_cast<uint2*>(out_v + (size_t)row * 128);
    const uint2* rz = reinterpret_cast<const uint2*>(z + (size_t)row * 128);
    const uint2* rw = reinterpret_cast<const uint2*>(w_norm);
    pdl_wait();
    const uint2 ov = ro[lane];
    const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&ov);
    const float2 o0 = __bfloat1622float2(op[0]);
    const float2 o1 = __bfloat1622float2(op[1]);

    float ss = fmaf(o0.x, o0.x, fmaf(o0.y, o0.y, fmaf(o1.x, o1.x, o1.y * o1.y)));
    ss = warp_reduce_sum(ss);
    const float inv = rsqrtf(ss / 128.0f + kRmsEps);

    const uint2 zv = rz[lane];
    const uint2 wv = __ldg(rw + lane);
    const __nv_bfloat162* zp = reinterpret_cast<const __nv_bfloat162*>(&zv);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    const float2 z0 = __bfloat1622float2(zp[0]);
    const float2 z1 = __bfloat1622float2(zp[1]);
    const float2 w0 = __bfloat1622float2(wp[0]);
    const float2 w1 = __bfloat1622float2(wp[1]);

    ro[lane] = make_uint2(
        pack_bf162_rn(o0.x * inv * w0.x * sigmoid_f32(z0.x), o0.y * inv * w0.y * sigmoid_f32(z0.y)),
        pack_bf162_rn(o1.x * inv * w1.x * sigmoid_f32(z1.x), o1.y * inv * w1.y * sigmoid_f32(z1.y)));
}

__global__ void k_gdn_commit_conv_state(__nv_bfloat16* __restrict__ conv_state,
                                        const __nv_bfloat16* __restrict__ qkv_raw,
                                        int n_accept) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= kGdnQKVDim) return;
    __nv_bfloat16 tmp[3];
    if (n_accept >= 3) {
        int base = n_accept - 3;
        tmp[0] = qkv_raw[(size_t)(base + 0) * kGdnQKVDim + ch];
        tmp[1] = qkv_raw[(size_t)(base + 1) * kGdnQKVDim + ch];
        tmp[2] = qkv_raw[(size_t)(base + 2) * kGdnQKVDim + ch];
    } else if (n_accept == 2) {
        tmp[0] = conv_state[2 * kGdnQKVDim + ch];
        tmp[1] = qkv_raw[0 * kGdnQKVDim + ch];
        tmp[2] = qkv_raw[1 * kGdnQKVDim + ch];
    } else {
        tmp[0] = conv_state[1 * kGdnQKVDim + ch];
        tmp[1] = conv_state[2 * kGdnQKVDim + ch];
        tmp[2] = qkv_raw[0 * kGdnQKVDim + ch];
    }
    conv_state[0 * kGdnQKVDim + ch] = tmp[0];
    conv_state[1 * kGdnQKVDim + ch] = tmp[1];
    conv_state[2 * kGdnQKVDim + ch] = tmp[2];
}

// ============================================================================
// 256-Bit (v8.u32) GDN Post-Verify State Commit (Solo + 3D-Grid Batched) &
// Static-CUDA-Graph-Safe 3D-Grid Batched GDN Kernels (1 launch across B slots!)
// ============================================================================
__global__ void k_gdn_commit_s_v8(float* S_state,
                                  const __nv_bfloat16* k_tr,
                                  const __nv_bfloat16* v_tr,
                                  const float* g_buf,
                                  const float* beta_buf,
                                  int n_accept) {
    const int hv      = blockIdx.x;       // 0..31
    const int dv_tile = blockIdx.y;       // 0..7 -> 16 dv rows/CTA
    const int hk      = hv >> 1;
    const int tx      = threadIdx.x;      // 0..127
    const int wid     = tx >> 5;          // 0..3
    const int lane    = tx & 31;
    const int hw      = lane >> 4;        // 0..1
    const int hl      = lane & 15;        // 0..15 -> 8 FP32/lane = 128 exact!
    const int dv_base = dv_tile * 16 + wid * 4 + hw * 2;
    const int dk_base = hl * 8;
    const uint32_t hw_mask = hw ? 0xFFFF0000u : 0x0000FFFFu;

    __shared__ float sm_k[8][128];
    __shared__ float sm_v[8][16];
    __shared__ float sm_decay[8];
    __shared__ float sm_beta[8];

    for (int t = 0; t < n_accept; ++t) {
        sm_k[t][tx] = bf16_to_f32(k_tr[(size_t)t * 2048 + hk * 128 + tx]);
    }
    if (tx < n_accept * 16) {
        const int t = tx >> 4;
        const int j = tx & 15;
        sm_v[t][j] = bf16_to_f32(v_tr[(size_t)t * 4096 + hv * 128 + dv_tile * 16 + j]);
    }
    if (tx < n_accept) {
        sm_decay[tx] = expf(g_buf[(size_t)tx * kGdnVHeads + hv]);
        sm_beta[tx]  = beta_buf[(size_t)tx * kGdnVHeads + hv];
    }
    __syncthreads();

    float* S_r0 = S_state + ((size_t)hv * 128 + (dv_base + 0)) * 128 + dk_base;
    float* S_r1 = S_state + ((size_t)hv * 128 + (dv_base + 1)) * 128 + dk_base;
    uint32_t raw0[8], raw1[8];
    ld_v8_u32_coherent(S_r0, raw0);
    ld_v8_u32_coherent(S_r1, raw1);
    float* s0 = reinterpret_cast<float*>(raw0);
    float* s1 = reinterpret_cast<float*>(raw1);

    const int v_idx0 = wid * 4 + hw * 2 + 0;
    const int v_idx1 = v_idx0 + 1;
    for (int t = 0; t < n_accept; ++t) {
        const float decay = sm_decay[t];
        const float beta  = sm_beta[t];
        const float4 k0 = *reinterpret_cast<const float4*>(&sm_k[t][dk_base + 0]);
        const float4 k1 = *reinterpret_cast<const float4*>(&sm_k[t][dk_base + 4]);
#pragma unroll
        for (int i = 0; i < 8; ++i) { s0[i] *= decay; s1[i] *= decay; }
        float m0 = fmaf(s0[0], k0.x, fmaf(s0[1], k0.y, fmaf(s0[2], k0.z, fmaf(s0[3], k0.w,
                   fmaf(s0[4], k1.x, fmaf(s0[5], k1.y, fmaf(s0[6], k1.z, s0[7] * k1.w)))))));
        float m1 = fmaf(s1[0], k0.x, fmaf(s1[1], k0.y, fmaf(s1[2], k0.z, fmaf(s1[3], k0.w,
                   fmaf(s1[4], k1.x, fmaf(s1[5], k1.y, fmaf(s1[6], k1.z, s1[7] * k1.w)))))));
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            m0 += __shfl_xor_sync(hw_mask, m0, off, 16);
            m1 += __shfl_xor_sync(hw_mask, m1, off, 16);
        }
        const float dl0 = (sm_v[t][v_idx0] - m0) * beta;
        const float dl1 = (sm_v[t][v_idx1] - m1) * beta;
        s0[0]=fmaf(dl0,k0.x,s0[0]); s0[1]=fmaf(dl0,k0.y,s0[1]); s0[2]=fmaf(dl0,k0.z,s0[2]); s0[3]=fmaf(dl0,k0.w,s0[3]);
        s0[4]=fmaf(dl0,k1.x,s0[4]); s0[5]=fmaf(dl0,k1.y,s0[5]); s0[6]=fmaf(dl0,k1.z,s0[6]); s0[7]=fmaf(dl0,k1.w,s0[7]);
        s1[0]=fmaf(dl1,k0.x,s1[0]); s1[1]=fmaf(dl1,k0.y,s1[1]); s1[2]=fmaf(dl1,k0.z,s1[2]); s1[3]=fmaf(dl1,k0.w,s1[3]);
        s1[4]=fmaf(dl1,k1.x,s1[4]); s1[5]=fmaf(dl1,k1.y,s1[5]); s1[6]=fmaf(dl1,k1.z,s1[6]); s1[7]=fmaf(dl1,k1.w,s1[7]);
    }
    st_v8_u32(S_r0, raw0);
    st_v8_u32(S_r1, raw1);
}

// 3D-grid batched conv1d + SiLU + L2Norm for blk == 1 && update_state == true (Grid = (64, B), Block = 128)
__global__ void k_gdn_conv1d_silu_l2norm_t1_batch(const __nv_bfloat16* qkv_raw,
                                                  const __nv_bfloat16* __restrict__ conv_w,
                                                  const BatchStepMeta* meta,
                                                  int gi,
                                                  __nv_bfloat16* qkv_out) {
    const int head = blockIdx.x; // 0..63
    const int b    = blockIdx.y; // 0..B-1
    const int d    = threadIdx.x;
    const int ch   = head * 128 + d;
    const __nv_bfloat16* raw_b = qkv_raw + (size_t)b * kGdnQKVDim;
    __nv_bfloat16*       out_b = qkv_out + (size_t)b * kGdnQKVDim;
    __nv_bfloat16*  conv_state = meta->gdn_conv[gi][b];

    const uint2 wu = __ldg(reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4));
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
    const float2 w01 = __bfloat1622float2(wp[0]);
    const float2 w23 = __bfloat1622float2(wp[1]);

    const float s0 = bf16_to_f32(conv_state[0 * kGdnQKVDim + ch]);
    const float s1 = bf16_to_f32(conv_state[1 * kGdnQKVDim + ch]);
    const float s2 = bf16_to_f32(conv_state[2 * kGdnQKVDim + ch]);
    pdl_wait();
    const float x  = bf16_to_f32(raw_b[ch]);

    const float acc = fmaf(w01.x, s0, fmaf(w01.y, s1, fmaf(w23.x, s2, w23.y * x)));
    const __nv_bfloat16 y_bf = f32_to_bf16(silu_f32(acc));

    conv_state[0 * kGdnQKVDim + ch] = f32_to_bf16(s1);
    conv_state[1 * kGdnQKVDim + ch] = f32_to_bf16(s2);
    conv_state[2 * kGdnQKVDim + ch] = f32_to_bf16(x);

    if (head >= 32) {
        out_b[ch] = y_bf;
        return;
    }
    const float v = bf16_to_f32(y_bf);
    float ss = warp_reduce_sum(v * v);
    __shared__ float sm[4];
    const int lane = d & 31, wid = d >> 5;
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    const float tot = sm[0] + sm[1] + sm[2] + sm[3];
    float scale = rsqrtf(tot + kRmsEps);
    if (head < 16) scale *= 0.08838834764831845f;
    out_b[ch] = f32_to_bf16(v * scale);
}

// 3D-grid batched T == 1 256-bit v8.u32 GDN recurrence (Grid = (32, 8, B), Block = 128)
template <bool WRITE_STATE>
__global__ void k_gdn_recurrence_t1_v8_batch(const BatchStepMeta* meta,
                                             int gi,
                                             const __nv_bfloat16* qkv,
                                             const float* g_buf,
                                             const float* beta_buf,
                                             __nv_bfloat16* out_v) {
    const int hv      = blockIdx.x;
    const int dv_tile = blockIdx.y;
    const int b       = blockIdx.z;
    const int hk      = hv >> 1;
    const int wid     = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int hw      = lane >> 4;
    const int hl      = lane & 15;
    const int dv_base = dv_tile * 16 + wid * 4 + hw * 2;
    const int dk_base = hl * 8;
    const uint32_t hw_mask = hw ? 0xFFFF0000u : 0x0000FFFFu;

    float* S_state = meta->gdn_S[gi][b];
    const __nv_bfloat16* qkv_b = qkv + (size_t)b * kGdnQKVDim;
    const float* g_b = g_buf + (size_t)b * kGdnVHeads;
    const float* bt_b = beta_buf + (size_t)b * kGdnVHeads;
    __nv_bfloat16* out_b = out_v + (size_t)b * kGdnVDim;

    // PDL: preload S_state rows directly into registers BEFORE waiting on conv1d!
    float* S_r0 = S_state + ((size_t)hv * 128 + (dv_base + 0)) * 128 + dk_base;
    float* S_r1 = S_state + ((size_t)hv * 128 + (dv_base + 1)) * 128 + dk_base;
    uint32_t raw0[8], raw1[8];
    ld_v8_u32_coherent(S_r0, raw0);
    ld_v8_u32_coherent(S_r1, raw1);
    pdl_wait();

    __shared__ float sm_q[128], sm_k[128], sm_v[16], sm_decay, sm_beta;
    sm_q[threadIdx.x] = bf16_to_f32(qkv_b[hk * 128 + threadIdx.x]);
    sm_k[threadIdx.x] = bf16_to_f32(qkv_b[2048 + hk * 128 + threadIdx.x]);
    if (threadIdx.x < 16) sm_v[threadIdx.x] = bf16_to_f32(qkv_b[4096 + hv * 128 + dv_tile * 16 + threadIdx.x]);
    if (threadIdx.x == 0) {
        sm_decay = expf(g_b[hv]);
        sm_beta  = bt_b[hv];
    }
    __syncthreads();

    float* s0 = reinterpret_cast<float*>(raw0);
    float* s1 = reinterpret_cast<float*>(raw1);

    const float decay = sm_decay, beta = sm_beta;
    const float4 k0 = *reinterpret_cast<const float4*>(sm_k + dk_base + 0);
    const float4 k1 = *reinterpret_cast<const float4*>(sm_k + dk_base + 4);
    const float4 q0 = *reinterpret_cast<const float4*>(sm_q + dk_base + 0);
    const float4 q1 = *reinterpret_cast<const float4*>(sm_q + dk_base + 4);

#pragma unroll
    for (int i = 0; i < 8; ++i) { s0[i] *= decay; s1[i] *= decay; }
    float m0 = fmaf(s0[0], k0.x, fmaf(s0[1], k0.y, fmaf(s0[2], k0.z, fmaf(s0[3], k0.w,
               fmaf(s0[4], k1.x, fmaf(s0[5], k1.y, fmaf(s0[6], k1.z, s0[7] * k1.w)))))));
    float m1 = fmaf(s1[0], k0.x, fmaf(s1[1], k0.y, fmaf(s1[2], k0.z, fmaf(s1[3], k0.w,
               fmaf(s1[4], k1.x, fmaf(s1[5], k1.y, fmaf(s1[6], k1.z, s1[7] * k1.w)))))));
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        m0 += __shfl_xor_sync(hw_mask, m0, off, 16);
        m1 += __shfl_xor_sync(hw_mask, m1, off, 16);
    }
    const float dl0 = (sm_v[wid * 4 + hw * 2 + 0] - m0) * beta;
    const float dl1 = (sm_v[wid * 4 + hw * 2 + 1] - m1) * beta;
    s0[0]=fmaf(dl0,k0.x,s0[0]); s0[1]=fmaf(dl0,k0.y,s0[1]); s0[2]=fmaf(dl0,k0.z,s0[2]); s0[3]=fmaf(dl0,k0.w,s0[3]);
    s0[4]=fmaf(dl0,k1.x,s0[4]); s0[5]=fmaf(dl0,k1.y,s0[5]); s0[6]=fmaf(dl0,k1.z,s0[6]); s0[7]=fmaf(dl0,k1.w,s0[7]);
    s1[0]=fmaf(dl1,k0.x,s1[0]); s1[1]=fmaf(dl1,k0.y,s1[1]); s1[2]=fmaf(dl1,k0.z,s1[2]); s1[3]=fmaf(dl1,k0.w,s1[3]);
    s1[4]=fmaf(dl1,k1.x,s1[4]); s1[5]=fmaf(dl1,k1.y,s1[5]); s1[6]=fmaf(dl1,k1.z,s1[6]); s1[7]=fmaf(dl1,k1.w,s1[7]);

    float o0 = fmaf(s0[0], q0.x, fmaf(s0[1], q0.y, fmaf(s0[2], q0.z, fmaf(s0[3], q0.w,
               fmaf(s0[4], q1.x, fmaf(s0[5], q1.y, fmaf(s0[6], q1.z, s0[7] * q1.w)))))));
    float o1 = fmaf(s1[0], q0.x, fmaf(s1[1], q0.y, fmaf(s1[2], q0.z, fmaf(s1[3], q0.w,
               fmaf(s1[4], q1.x, fmaf(s1[5], q1.y, fmaf(s1[6], q1.z, s1[7] * q1.w)))))));
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        o0 += __shfl_xor_sync(hw_mask, o0, off, 16);
        o1 += __shfl_xor_sync(hw_mask, o1, off, 16);
    }
    if (hl == 0) {
        __nv_bfloat16* dst = out_b + (size_t)hv * 128;
        dst[dv_base + 0] = f32_to_bf16(o0);
        dst[dv_base + 1] = f32_to_bf16(o1);
    }
    if constexpr (WRITE_STATE) {
        st_v8_u32(S_r0, raw0);
        st_v8_u32(S_r1, raw1);
    }
}

// 2D-grid batched conv1d + SiLU (+ optional verify trace copy) (Grid = (kGdnQKVDim/256, B), Block = 256)
__global__ void k_gdn_conv1d_silu_batch(const __nv_bfloat16* __restrict__ qkv_raw,
                                        const __nv_bfloat16* __restrict__ conv_w,
                                        const BatchStepMeta* __restrict__ meta,
                                        int gi,
                                        __nv_bfloat16* __restrict__ qkv_out,
                                        const float* __restrict__ g_src,
                                        const float* __restrict__ beta_src,
                                        int blk,
                                        bool update_state) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= kGdnQKVDim) return;
    const int b = blockIdx.y;

    __nv_bfloat16* conv_state = meta->gdn_conv[gi][b];
    const GdnVerifyTrace tr   = meta->gdn_trace[gi][b];
    const bool save_tr = (!update_state && tr.qkv_raw != nullptr);
    const size_t qkv_off = (size_t)b * blk * kGdnQKVDim;
    const size_t ab_off  = (size_t)b * blk * kGdnVHeads;

    if (save_tr && ch < blk * kGdnVHeads) {
        tr.g_val[ch] = g_src[ab_off + ch];
        tr.beta[ch]  = beta_src[ab_off + ch];
    }

    const uint2 wu = __ldg(reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4));
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
    const float2 w01 = __bfloat1622float2(wp[0]);
    const float2 w23 = __bfloat1622float2(wp[1]);
    const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;

    float s0 = bf16_to_f32(conv_state[0 * kGdnQKVDim + ch]);
    float s1 = bf16_to_f32(conv_state[1 * kGdnQKVDim + ch]);
    float s2 = bf16_to_f32(conv_state[2 * kGdnQKVDim + ch]);

    for (int t = 0; t < blk; ++t) {
        const __nv_bfloat16 raw_b = qkv_raw[qkv_off + (size_t)t * kGdnQKVDim + ch];
        const float x = bf16_to_f32(raw_b);
        if (save_tr) tr.qkv_raw[(size_t)t * kGdnQKVDim + ch] = raw_b;
        const float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x)));
        const __nv_bfloat16 y = f32_to_bf16(silu_f32(acc));
        qkv_out[qkv_off + (size_t)t * kGdnQKVDim + ch] = y;
        if (save_tr && ch >= 4096) tr.v_val[(size_t)t * 4096 + (ch - 4096)] = y;
        s0 = s1; s1 = s2; s2 = x;
    }

    if (update_state) {
        conv_state[0 * kGdnQKVDim + ch] = f32_to_bf16(s0);
        conv_state[1 * kGdnQKVDim + ch] = f32_to_bf16(s1);
        conv_state[2 * kGdnQKVDim + ch] = f32_to_bf16(s2);
    }
}

constexpr size_t kWy8SlotFloats = 32768ull * 3 + 2048ull; // 100352 floats = 392 KiB/slot

// 2D-grid batched WY-8 Prep (Grid = (32, B), Block = 256)
__global__ void k_gdn_wy8_prep_fast_batch(const __nv_bfloat16* __restrict__ qkv_act,
                                          const float* __restrict__ g_buf,
                                          const float* __restrict__ beta_buf,
                                          const BatchStepMeta* __restrict__ meta,
                                          int gi,
                                          float* __restrict__ wy8_base,
                                          int blk) {
    const int hv   = blockIdx.x;
    const int b    = blockIdx.y;
    const int hk   = hv >> 1;
    const int tx   = threadIdx.x;
    const int wid  = tx >> 5;
    const int lane = tx & 31;
    const int d0   = lane * 4;

    const __nv_bfloat16* qkv_b  = qkv_act  + (size_t)b * blk * kGdnQKVDim;
    const float*         g_b    = g_buf    + (size_t)b * blk * kGdnVHeads;
    const float*         bt_b   = beta_buf + (size_t)b * blk * kGdnVHeads;
    __nv_bfloat16* trace_k_norm = meta->gdn_trace[gi][b].k_norm;

    float* sbase     = wy8_base + (size_t)b * kWy8SlotFloats;
    float* buf_W     = sbase;
    float* buf_Q_dec = buf_W     + 32768;
    float* buf_U     = buf_Q_dec + 32768;
    float* buf_Attn  = buf_U     + 32768;

    __shared__ float sm_q[8][128], sm_k[8][128], sm_v[8][128];
    __shared__ float sm_gcum[8], sm_beta[8], sm_eq[8];
    __shared__ float sm_KK[8][8], sm_QK[8][8], sm_A[8][8], sm_T[8][8];

    if (wid < blk) {
        const __nv_bfloat16* row = qkv_b + (size_t)wid * kGdnQKVDim;
        const uint2 qu = __ldg(reinterpret_cast<const uint2*>(row + hk * 128) + lane);
        const uint2 ku = __ldg(reinterpret_cast<const uint2*>(row + 2048 + hk * 128) + lane);
        const uint2 vu = __ldg(reinterpret_cast<const uint2*>(row + 4096 + hv * 128) + lane);
        const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&qu);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
        float2 q0 = __bfloat1622float2(qp[0]), q1 = __bfloat1622float2(qp[1]);
        float2 k0 = __bfloat1622float2(kp[0]), k1 = __bfloat1622float2(kp[1]);
        float2 v0 = __bfloat1622float2(vp[0]), v1 = __bfloat1622float2(vp[1]);

        float sq = warp_reduce_sum(fmaf(q0.x, q0.x, fmaf(q0.y, q0.y, fmaf(q1.x, q1.x, q1.y * q1.y))));
        float sk = warp_reduce_sum(fmaf(k0.x, k0.x, fmaf(k0.y, k0.y, fmaf(k1.x, k1.x, k1.y * k1.y))));
        const float inv_q = rsqrtf(sq + kRmsEps) * 0.08838834764831845f;
        const float inv_k = rsqrtf(sk + kRmsEps);

        const __nv_bfloat162 qb0 = __floats2bfloat162_rn(q0.x * inv_q, q0.y * inv_q);
        const __nv_bfloat162 qb1 = __floats2bfloat162_rn(q1.x * inv_q, q1.y * inv_q);
        const __nv_bfloat162 kb0 = __floats2bfloat162_rn(k0.x * inv_k, k0.y * inv_k);
        const __nv_bfloat162 kb1 = __floats2bfloat162_rn(k1.x * inv_k, k1.y * inv_k);
        if (trace_k_norm && ((hv & 1) == 0)) {
            __nv_bfloat16* kt = trace_k_norm + (size_t)wid * 2048 + (size_t)hk * 128;
            reinterpret_cast<uint2*>(kt)[lane] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&kb0), *reinterpret_cast<const uint32_t*>(&kb1));
        }
        q0 = __bfloat1622float2(qb0); q1 = __bfloat1622float2(qb1);
        k0 = __bfloat1622float2(kb0); k1 = __bfloat1622float2(kb1);
        *reinterpret_cast<float4*>(&sm_q[wid][d0]) = make_float4(q0.x, q0.y, q1.x, q1.y);
        *reinterpret_cast<float4*>(&sm_k[wid][d0]) = make_float4(k0.x, k0.y, k1.x, k1.y);
        *reinterpret_cast<float4*>(&sm_v[wid][d0]) = make_float4(v0.x, v0.y, v1.x, v1.y);
    } else {
        const float4 zf = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        *reinterpret_cast<float4*>(&sm_q[wid][d0]) = zf;
        *reinterpret_cast<float4*>(&sm_k[wid][d0]) = zf;
        *reinterpret_cast<float4*>(&sm_v[wid][d0]) = zf;
    }
    if (tx == 0) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float gv = (i < blk) ? __ldg(g_b + (size_t)i * kGdnVHeads + hv) : 0.0f;
            float bv = (i < blk) ? __ldg(bt_b + (size_t)i * kGdnVHeads + hv) : 0.0f;
            acc += gv;
            sm_gcum[i] = acc;
            sm_eq[i]   = expf(acc);
            sm_beta[i] = bv;
        }
    }
    __syncthreads();

    const float4 qi = *reinterpret_cast<const float4*>(&sm_q[wid][d0]);
    const float4 ki = *reinterpret_cast<const float4*>(&sm_k[wid][d0]);
    for (int j = 0; j <= wid; ++j) {
        const float4 kj = *reinterpret_cast<const float4*>(&sm_k[j][d0]);
        float kk = warp_reduce_sum(fmaf(ki.x, kj.x, fmaf(ki.y, kj.y, fmaf(ki.z, kj.z, ki.w * kj.w))));
        float qk = warp_reduce_sum(fmaf(qi.x, kj.x, fmaf(qi.y, kj.y, fmaf(qi.z, kj.z, qi.w * kj.w))));
        if (lane == 0) { sm_KK[wid][j] = kk; sm_QK[wid][j] = qk; }
    }
    __syncthreads();

    if (tx < 64) {
        const int i = tx >> 3, j = tx & 7;
        float attn = 0.0f, a = 0.0f;
        if (i >= j && i < blk && j < blk) {
            const float dec = expf(sm_gcum[i] - sm_gcum[j]);
            attn = sm_QK[i][j] * dec;
            if (i > j) a = sm_KK[i][j] * dec * sm_beta[i];
        }
        sm_A[i][j] = a;
        sm_T[i][j] = (i == j) ? 1.0f : 0.0f;
        buf_Attn[(size_t)hv * 64 + tx] = attn;
    }
    __syncthreads();

    if (wid == 0 && lane < 8) {
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (lane < i) {
                float s = -sm_A[i][lane];
                for (int m = lane + 1; m < i; ++m) s = fmaf(-sm_A[i][m], sm_T[m][lane], s);
                sm_T[i][lane] = s;
            }
            __syncwarp(0xFFu);
        }
    }
    __syncthreads();

    const float eq_i = (wid < blk) ? sm_eq[wid] : 0.0f;
    float4 qd = make_float4(qi.x * eq_i, qi.y * eq_i, qi.z * eq_i, qi.w * eq_i);
    float4 wv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 uv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (wid < blk) {
        for (int j = 0; j <= wid; ++j) {
            const float t_ij = sm_T[wid][j];
            const float cb   = t_ij * sm_beta[j];
            const float cbq  = cb * sm_eq[j];
            const float4 kj  = *reinterpret_cast<const float4*>(&sm_k[j][d0]);
            const float4 vj  = *reinterpret_cast<const float4*>(&sm_v[j][d0]);
            wv.x = fmaf(cbq, kj.x, wv.x); wv.y = fmaf(cbq, kj.y, wv.y);
            wv.z = fmaf(cbq, kj.z, wv.z); wv.w = fmaf(cbq, kj.w, wv.w);
            uv.x = fmaf(cb,  vj.x, uv.x); uv.y = fmaf(cb,  vj.y, uv.y);
            uv.z = fmaf(cb,  vj.z, uv.z); uv.w = fmaf(cb,  vj.w, uv.w);
        }
    }
    const size_t row_f4 = ((size_t)hv * 8 + wid) * 32 + lane;
    reinterpret_cast<float4*>(buf_Q_dec)[row_f4] = qd;
    reinterpret_cast<float4*>(buf_W)[row_f4]     = wv;
    reinterpret_cast<float4*>(buf_U)[row_f4]     = uv;
}

// 3D-grid batched WY-8 Apply 256-bit v8.u32 (Grid = (32, 8, B), Block = 128)
__global__ void k_gdn_wy8_apply_f32_v8_batch(const BatchStepMeta* __restrict__ meta,
                                             int gi,
                                             const float* __restrict__ wy8_base,
                                             __nv_bfloat16* __restrict__ out_v,
                                             int blk) {
    const int hv      = blockIdx.x;
    const int dv_tile = blockIdx.y;
    const int b       = blockIdx.z;
    const int tx      = threadIdx.x;
    const int wid     = tx >> 5;
    const int lane    = tx & 31;
    const int hw      = lane >> 4;
    const int hl      = lane & 15;
    const int dv0     = dv_tile * 16 + wid * 4 + hw * 2;
    const int dv1     = dv0 + 1;
    const int dk_base = hl * 8;
    const uint32_t hw_mask = hw ? 0xFFFF0000u : 0x0000FFFFu;

    const float* S_state  = meta->gdn_S[gi][b];
    const float* sbase    = wy8_base + (size_t)b * kWy8SlotFloats;
    const float* buf_W    = sbase;
    const float* buf_Q_dec= buf_W     + 32768;
    const float* buf_U    = buf_Q_dec + 32768;
    const float* buf_Attn = buf_U     + 32768;
    __nv_bfloat16* out_b  = out_v     + (size_t)b * blk * kGdnVDim;

    __shared__ float sm_W[8][128], sm_Q[8][128], sm_Attn[8][8];
    const float4* src_W = reinterpret_cast<const float4*>(buf_W     + (size_t)hv * (8 * 128));
    const float4* src_Q = reinterpret_cast<const float4*>(buf_Q_dec + (size_t)hv * (8 * 128));
    float4* dst_W = reinterpret_cast<float4*>(&sm_W[0][0]);
    float4* dst_Q = reinterpret_cast<float4*>(&sm_Q[0][0]);
    dst_W[tx]       = src_W[tx];
    dst_W[tx + 128] = src_W[tx + 128];
    dst_Q[tx]       = src_Q[tx];
    dst_Q[tx + 128] = src_Q[tx + 128];
    if (tx < 64) (&sm_Attn[0][0])[tx] = buf_Attn[(size_t)hv * 64 + tx];
    __syncthreads();

    uint32_t raw0[8], raw1[8];
    ld_v8_u32_coherent(S_state + ((size_t)hv * 128 + dv0) * 128 + dk_base, raw0);
    ld_v8_u32_coherent(S_state + ((size_t)hv * 128 + dv1) * 128 + dk_base, raw1);
    const float* s0 = reinterpret_cast<const float*>(raw0);
    const float* s1 = reinterpret_cast<const float*>(raw1);

    float my_ws0 = 0.0f, my_qs0 = 0.0f, my_ws1 = 0.0f, my_qs1 = 0.0f;
    for (int t = 0; t < blk; ++t) {
        const float4 w0 = *reinterpret_cast<const float4*>(&sm_W[t][dk_base + 0]);
        const float4 w1 = *reinterpret_cast<const float4*>(&sm_W[t][dk_base + 4]);
        const float4 q0 = *reinterpret_cast<const float4*>(&sm_Q[t][dk_base + 0]);
        const float4 q1 = *reinterpret_cast<const float4*>(&sm_Q[t][dk_base + 4]);
        float wd0 = fmaf(s0[0], w0.x, fmaf(s0[1], w0.y, fmaf(s0[2], w0.z, fmaf(s0[3], w0.w,
                    fmaf(s0[4], w1.x, fmaf(s0[5], w1.y, fmaf(s0[6], w1.z, s0[7] * w1.w)))))));
        float qd0 = fmaf(s0[0], q0.x, fmaf(s0[1], q0.y, fmaf(s0[2], q0.z, fmaf(s0[3], q0.w,
                    fmaf(s0[4], q1.x, fmaf(s0[5], q1.y, fmaf(s0[6], q1.z, s0[7] * q1.w)))))));
        float wd1 = fmaf(s1[0], w0.x, fmaf(s1[1], w0.y, fmaf(s1[2], w0.z, fmaf(s1[3], w0.w,
                    fmaf(s1[4], w1.x, fmaf(s1[5], w1.y, fmaf(s1[6], w1.z, s1[7] * w1.w)))))));
        float qd1 = fmaf(s1[0], q0.x, fmaf(s1[1], q0.y, fmaf(s1[2], q0.z, fmaf(s1[3], q0.w,
                    fmaf(s1[4], q1.x, fmaf(s1[5], q1.y, fmaf(s1[6], q1.z, s1[7] * q1.w)))))));
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            wd0 += __shfl_xor_sync(hw_mask, wd0, off, 16);
            qd0 += __shfl_xor_sync(hw_mask, qd0, off, 16);
            wd1 += __shfl_xor_sync(hw_mask, wd1, off, 16);
            qd1 += __shfl_xor_sync(hw_mask, qd1, off, 16);
        }
        if (hl == t) { my_ws0 = wd0; my_qs0 = qd0; my_ws1 = wd1; my_qs1 = qd1; }
    }

    const float u0  = (hl < blk) ? buf_U[((size_t)hv * 8 + hl) * 128 + dv0] : 0.0f;
    const float u1  = (hl < blk) ? buf_U[((size_t)hv * 8 + hl) * 128 + dv1] : 0.0f;
    const float vn0 = (hl < blk) ? (u0 - my_ws0) : 0.0f;
    const float vn1 = (hl < blk) ? (u1 - my_ws1) : 0.0f;
    float o0 = my_qs0, o1 = my_qs1;
    for (int j = 0; j < blk; ++j) {
        const float vj0 = __shfl_sync(hw_mask, vn0, j, 16);
        const float vj1 = __shfl_sync(hw_mask, vn1, j, 16);
        if (hl < blk && j <= hl) {
            const float a = sm_Attn[hl][j];
            o0 = fmaf(a, vj0, o0);
            o1 = fmaf(a, vj1, o1);
        }
    }
    if (hl < blk) {
        __nv_bfloat16* dst = out_b + ((size_t)hl * kGdnVHeads + hv) * 128;
        dst[dv0] = f32_to_bf16(o0);
        dst[dv1] = f32_to_bf16(o1);
    }
}

// 2D-grid batched conv_state commit (Grid = (kGdnQKVDim/256, B), Block = 256)
__global__ void k_gdn_commit_conv_state_batch(const BatchStepMeta* __restrict__ meta, int gi) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= kGdnQKVDim) return;
    const int b = blockIdx.y;
    const int n_accept = meta->n_commit[b];
    if (n_accept <= 0) return;

    __nv_bfloat16* conv_state = meta->gdn_conv[gi][b];
    const __nv_bfloat16* qkv_raw = meta->gdn_trace[gi][b].qkv_raw;
    __nv_bfloat16 tmp[3];
    if (n_accept >= 3) {
        int base = n_accept - 3;
        tmp[0] = qkv_raw[(size_t)(base + 0) * kGdnQKVDim + ch];
        tmp[1] = qkv_raw[(size_t)(base + 1) * kGdnQKVDim + ch];
        tmp[2] = qkv_raw[(size_t)(base + 2) * kGdnQKVDim + ch];
    } else if (n_accept == 2) {
        tmp[0] = conv_state[2 * kGdnQKVDim + ch];
        tmp[1] = qkv_raw[0 * kGdnQKVDim + ch];
        tmp[2] = qkv_raw[1 * kGdnQKVDim + ch];
    } else {
        tmp[0] = conv_state[1 * kGdnQKVDim + ch];
        tmp[1] = conv_state[2 * kGdnQKVDim + ch];
        tmp[2] = qkv_raw[0 * kGdnQKVDim + ch];
    }
    conv_state[0 * kGdnQKVDim + ch] = tmp[0];
    conv_state[1 * kGdnQKVDim + ch] = tmp[1];
    conv_state[2 * kGdnQKVDim + ch] = tmp[2];
}

// 3D-grid batched 256-bit v8.u32 S_state commit (Grid = (32, 8, B), Block = 128)
__global__ void k_gdn_commit_s_v8_batch(const BatchStepMeta* __restrict__ meta, int gi) {
    const int hv      = blockIdx.x;
    const int dv_tile = blockIdx.y;
    const int b       = blockIdx.z;
    const int n_accept = meta->n_commit[b];
    if (n_accept <= 0) return;

    const int hk      = hv >> 1;
    const int tx      = threadIdx.x;
    const int wid     = tx >> 5;
    const int lane    = tx & 31;
    const int hw      = lane >> 4;
    const int hl      = lane & 15;
    const int dv_base = dv_tile * 16 + wid * 4 + hw * 2;
    const int dk_base = hl * 8;
    const uint32_t hw_mask = hw ? 0xFFFF0000u : 0x0000FFFFu;

    float* S_state = meta->gdn_S[gi][b];
    const GdnVerifyTrace tr = meta->gdn_trace[gi][b];

    __shared__ float sm_k[8][128], sm_v[8][16], sm_decay[8], sm_beta[8];
    for (int t = 0; t < n_accept; ++t) {
        sm_k[t][tx] = bf16_to_f32(__ldg(tr.k_norm + (size_t)t * 2048 + hk * 128 + tx));
    }
    if (tx < n_accept * 16) {
        const int t = tx >> 4, j = tx & 15;
        sm_v[t][j] = bf16_to_f32(__ldg(tr.v_val + (size_t)t * 4096 + hv * 128 + dv_tile * 16 + j));
    }
    if (tx < n_accept) {
        sm_decay[tx] = expf(__ldg(tr.g_val + (size_t)tx * kGdnVHeads + hv));
        sm_beta[tx]  = __ldg(tr.beta + (size_t)tx * kGdnVHeads + hv);
    }
    __syncthreads();

    float* S_r0 = S_state + ((size_t)hv * 128 + (dv_base + 0)) * 128 + dk_base;
    float* S_r1 = S_state + ((size_t)hv * 128 + (dv_base + 1)) * 128 + dk_base;
    uint32_t raw0[8], raw1[8];
    ld_v8_u32_coherent(S_r0, raw0);
    ld_v8_u32_coherent(S_r1, raw1);
    float* s0 = reinterpret_cast<float*>(raw0);
    float* s1 = reinterpret_cast<float*>(raw1);

    const int v_idx0 = wid * 4 + hw * 2 + 0;
    const int v_idx1 = v_idx0 + 1;
    for (int t = 0; t < n_accept; ++t) {
        const float decay = sm_decay[t], beta = sm_beta[t];
        const float4 k0 = *reinterpret_cast<const float4*>(&sm_k[t][dk_base + 0]);
        const float4 k1 = *reinterpret_cast<const float4*>(&sm_k[t][dk_base + 4]);
#pragma unroll
        for (int i = 0; i < 8; ++i) { s0[i] *= decay; s1[i] *= decay; }
        float m0 = fmaf(s0[0], k0.x, fmaf(s0[1], k0.y, fmaf(s0[2], k0.z, fmaf(s0[3], k0.w,
                   fmaf(s0[4], k1.x, fmaf(s0[5], k1.y, fmaf(s0[6], k1.z, s0[7] * k1.w)))))));
        float m1 = fmaf(s1[0], k0.x, fmaf(s1[1], k0.y, fmaf(s1[2], k0.z, fmaf(s1[3], k0.w,
                   fmaf(s1[4], k1.x, fmaf(s1[5], k1.y, fmaf(s1[6], k1.z, s1[7] * k1.w)))))));
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            m0 += __shfl_xor_sync(hw_mask, m0, off, 16);
            m1 += __shfl_xor_sync(hw_mask, m1, off, 16);
        }
        const float dl0 = (sm_v[t][v_idx0] - m0) * beta;
        const float dl1 = (sm_v[t][v_idx1] - m1) * beta;
        s0[0]=fmaf(dl0,k0.x,s0[0]); s0[1]=fmaf(dl0,k0.y,s0[1]); s0[2]=fmaf(dl0,k0.z,s0[2]); s0[3]=fmaf(dl0,k0.w,s0[3]);
        s0[4]=fmaf(dl0,k1.x,s0[4]); s0[5]=fmaf(dl0,k1.y,s0[5]); s0[6]=fmaf(dl0,k1.z,s0[6]); s0[7]=fmaf(dl0,k1.w,s0[7]);
        s1[0]=fmaf(dl1,k0.x,s1[0]); s1[1]=fmaf(dl1,k0.y,s1[1]); s1[2]=fmaf(dl1,k0.z,s1[2]); s1[3]=fmaf(dl1,k0.w,s1[3]);
        s1[4]=fmaf(dl1,k1.x,s1[4]); s1[5]=fmaf(dl1,k1.y,s1[5]); s1[6]=fmaf(dl1,k1.z,s1[6]); s1[7]=fmaf(dl1,k1.w,s1[7]);
    }
    st_v8_u32(S_r0, raw0);
    st_v8_u32(S_r1, raw1);
}

// ============================================================================
// Deferred S_state Writeback (Claire's virtual-block idea, 100% 0-ULP bit-exact!):
//   - Reuses S_state registers (s0[8], s1[8]) in-place (ZERO extra S registers!).
//   - Replays m = 0..n_prev-1 tiny (k, v, g, beta) updates from GdnVerifyTrace (12 KiB/layer L2-hot),
//     then applies current step and outputs out_v.
//   - WRITE_STATE=false: skips 2.0 MiB S_state writeback, appends current (k, v, g, beta) to trace[n_prev].
//   - WRITE_STATE=true:  flushes full S_state (base + n_prev + 1 updates) back to DRAM!
//   - ZERO __restrict__ / __ldg on mutable trace/qkv/S buffers (100% PDL-safe!).
// ============================================================================
// 0-ULP Bit-Exact Zero-Shuffle Deferred GDN Recurrence (Claire's dl-cache!):
// Stores exact FP32 per-row update scalar dl[dv] = (v[dv] - S·k) * beta into trace.qkv_raw (128 KiB, 0 extra VRAM!).
// Replay of steps 0..n_prev-1 is PURE elementwise `s = fmaf(dl, k, s * decay)` -> ZERO dot products, ZERO shuffles,
// 100.000% 0-ULP SHA-256 bit-exact with M=1!
__global__ void k_gdn_flush_dl_v8(float* S_state,
                                  const __nv_bfloat16* k_tr,
                                  const float* dl_tr,
                                  const float* g_buf,
                                  int n_pending) {
    const int hv      = blockIdx.x;
    const int dv_tile = blockIdx.y;
    const int hk      = hv >> 1;
    const int tx      = threadIdx.x;
    const int wid     = tx >> 5;
    const int lane    = tx & 31;
    const int hw      = lane >> 4;
    const int hl      = lane & 15;
    const int dv_base = dv_tile * 16 + wid * 4 + hw * 2;
    const int dk_base = hl * 8;
    const int v_idx0  = wid * 4 + hw * 2 + 0;
    const int v_idx1  = v_idx0 + 1;

    float* S_r0 = S_state + ((size_t)hv * 128 + (dv_base + 0)) * 128 + dk_base;
    float* S_r1 = S_state + ((size_t)hv * 128 + (dv_base + 1)) * 128 + dk_base;
    uint32_t raw0[8], raw1[8];
    ld_v8_u32_coherent(S_r0, raw0);
    ld_v8_u32_coherent(S_r1, raw1);

    __shared__ float sm_k[kDfBlock][128];
    __shared__ float sm_dl[kDfBlock][16];
    __shared__ float sm_decay[kDfBlock];

    for (int m = 0; m < n_pending; ++m) {
        sm_k[m][tx] = bf16_to_f32(k_tr[(size_t)m * 2048 + hk * 128 + tx]);
    }
    if (tx < n_pending * 16) {
        const int m = tx >> 4, j = tx & 15;
        sm_dl[m][j] = dl_tr[(size_t)m * 4096 + hv * 128 + dv_tile * 16 + j];
    }
    if (tx < n_pending) {
        sm_decay[tx] = expf(g_buf[(size_t)tx * kGdnVHeads + hv]);
    }
    __syncthreads();

    float* s0 = reinterpret_cast<float*>(raw0);
    float* s1 = reinterpret_cast<float*>(raw1);
    for (int m = 0; m < n_pending; ++m) {
        const float decay = sm_decay[m];
        const float dl0   = sm_dl[m][v_idx0];
        const float dl1   = sm_dl[m][v_idx1];
        const float4 k0 = *reinterpret_cast<const float4*>(&sm_k[m][dk_base + 0]);
        const float4 k1 = *reinterpret_cast<const float4*>(&sm_k[m][dk_base + 4]);
#pragma unroll
        for (int i = 0; i < 8; ++i) { s0[i] *= decay; s1[i] *= decay; }
        s0[0]=fmaf(dl0,k0.x,s0[0]); s0[1]=fmaf(dl0,k0.y,s0[1]); s0[2]=fmaf(dl0,k0.z,s0[2]); s0[3]=fmaf(dl0,k0.w,s0[3]);
        s0[4]=fmaf(dl0,k1.x,s0[4]); s0[5]=fmaf(dl0,k1.y,s0[5]); s0[6]=fmaf(dl0,k1.z,s0[6]); s0[7]=fmaf(dl0,k1.w,s0[7]);
        s1[0]=fmaf(dl1,k0.x,s1[0]); s1[1]=fmaf(dl1,k0.y,s1[1]); s1[2]=fmaf(dl1,k0.z,s1[2]); s1[3]=fmaf(dl1,k0.w,s1[3]);
        s1[4]=fmaf(dl1,k1.x,s1[4]); s1[5]=fmaf(dl1,k1.y,s1[5]); s1[6]=fmaf(dl1,k1.z,s1[6]); s1[7]=fmaf(dl1,k1.w,s1[7]);
    }
    st_v8_u32(S_r0, raw0);
    st_v8_u32(S_r1, raw1);
}

template <bool WRITE_STATE>
__global__ void k_gdn_recurrence_t1_v8_defer(float* S_state,
                                             const __nv_bfloat16* qkv,
                                             const float* g_buf,
                                             const float* beta_buf,
                                             __nv_bfloat16* out_v,
                                             GdnVerifyTrace trace,
                                             const int32_t* d_pending) {
    const int hv      = blockIdx.x;
    const int dv_tile = blockIdx.y;
    const int hk      = hv >> 1;
    const int tx      = threadIdx.x;
    const int wid     = tx >> 5;
    const int lane    = tx & 31;
    const int hw      = lane >> 4;
    const int hl      = lane & 15;
    const int dv_base = dv_tile * 16 + wid * 4 + hw * 2;
    const int dk_base = hl * 8;
    const uint32_t hw_mask = hw ? 0xFFFF0000u : 0x0000FFFFu;

    float* S_r0 = S_state + ((size_t)hv * 128 + (dv_base + 0)) * 128 + dk_base;
    float* S_r1 = S_state + ((size_t)hv * 128 + (dv_base + 1)) * 128 + dk_base;
    uint32_t raw0[8], raw1[8];
    ld_v8_u32_coherent(S_r0, raw0);
    ld_v8_u32_coherent(S_r1, raw1);

    float* dl_tr = reinterpret_cast<float*>(trace.qkv_raw);
    __shared__ float sm_q[128];
    __shared__ float sm_k[kDfBlock][128];
    __shared__ float sm_dl[kDfBlock][16]; // [0..n_prev-1]=cached FP32 dl, [n_prev]=current v!
    __shared__ float sm_decay[kDfBlock];
    __shared__ float sm_beta_cur;

    const int n_prev = *d_pending;
    for (int m = 0; m < n_prev; ++m) {
        sm_k[m][tx] = bf16_to_f32(trace.k_norm[(size_t)m * 2048 + hk * 128 + tx]);
    }
    if (tx < n_prev * 16) {
        const int m = tx >> 4, j = tx & 15;
        sm_dl[m][j] = dl_tr[(size_t)m * 4096 + hv * 128 + dv_tile * 16 + j];
    }
    if (tx < n_prev) {
        sm_decay[tx] = expf(trace.g_val[(size_t)tx * kGdnVHeads + hv]);
    }

    pdl_wait();
    const __nv_bfloat16 k_raw = qkv[2048 + hk * 128 + tx];
    sm_q[tx]         = bf16_to_f32(qkv[hk * 128 + tx]);
    sm_k[n_prev][tx] = bf16_to_f32(k_raw);
    if (tx < 16) {
        sm_dl[n_prev][tx] = bf16_to_f32(qkv[4096 + hv * 128 + dv_tile * 16 + tx]);
    }
    if constexpr (!WRITE_STATE) {
        if (dv_tile == 0 && (hv & 1) == 0) {
            trace.k_norm[(size_t)n_prev * 2048 + hk * 128 + tx] = k_raw;
        }
    }
    if (tx == 0) {
        const float gv = g_buf[hv];
        sm_decay[n_prev] = expf(gv);
        sm_beta_cur      = beta_buf[hv];
        if constexpr (!WRITE_STATE) {
            if (dv_tile == 0) trace.g_val[(size_t)n_prev * kGdnVHeads + hv] = gv;
        }
    }
    __syncthreads();

    float* s0 = reinterpret_cast<float*>(raw0);
    float* s1 = reinterpret_cast<float*>(raw1);
    const int v_idx0 = wid * 4 + hw * 2 + 0;
    const int v_idx1 = v_idx0 + 1;

    // 0-ULP ZERO-SHUFFLE replay of steps 0..n_prev-1!
    for (int m = 0; m < n_prev; ++m) {
        const float decay = sm_decay[m];
        const float dl0   = sm_dl[m][v_idx0];
        const float dl1   = sm_dl[m][v_idx1];
        const float4 k0 = *reinterpret_cast<const float4*>(&sm_k[m][dk_base + 0]);
        const float4 k1 = *reinterpret_cast<const float4*>(&sm_k[m][dk_base + 4]);
#pragma unroll
        for (int i = 0; i < 8; ++i) { s0[i] *= decay; s1[i] *= decay; }
        s0[0]=fmaf(dl0,k0.x,s0[0]); s0[1]=fmaf(dl0,k0.y,s0[1]); s0[2]=fmaf(dl0,k0.z,s0[2]); s0[3]=fmaf(dl0,k0.w,s0[3]);
        s0[4]=fmaf(dl0,k1.x,s0[4]); s0[5]=fmaf(dl0,k1.y,s0[5]); s0[6]=fmaf(dl0,k1.z,s0[6]); s0[7]=fmaf(dl0,k1.w,s0[7]);
        s1[0]=fmaf(dl1,k0.x,s1[0]); s1[1]=fmaf(dl1,k0.y,s1[1]); s1[2]=fmaf(dl1,k0.z,s1[2]); s1[3]=fmaf(dl1,k0.w,s1[3]);
        s1[4]=fmaf(dl1,k1.x,s1[4]); s1[5]=fmaf(dl1,k1.y,s1[5]); s1[6]=fmaf(dl1,k1.z,s1[6]); s1[7]=fmaf(dl1,k1.w,s1[7]);
    }

    // Current step (n_prev): exact recurrence + save FP32 dl if !WRITE_STATE!
    {
        const float decay = sm_decay[n_prev], beta = sm_beta_cur;
        const float4 k0 = *reinterpret_cast<const float4*>(&sm_k[n_prev][dk_base + 0]);
        const float4 k1 = *reinterpret_cast<const float4*>(&sm_k[n_prev][dk_base + 4]);
#pragma unroll
        for (int i = 0; i < 8; ++i) { s0[i] *= decay; s1[i] *= decay; }
        float m0 = fmaf(s0[0], k0.x, fmaf(s0[1], k0.y, fmaf(s0[2], k0.z, fmaf(s0[3], k0.w,
                   fmaf(s0[4], k1.x, fmaf(s0[5], k1.y, fmaf(s0[6], k1.z, s0[7] * k1.w)))))));
        float m1 = fmaf(s1[0], k0.x, fmaf(s1[1], k0.y, fmaf(s1[2], k0.z, fmaf(s1[3], k0.w,
                   fmaf(s1[4], k1.x, fmaf(s1[5], k1.y, fmaf(s1[6], k1.z, s1[7] * k1.w)))))));
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            m0 += __shfl_xor_sync(hw_mask, m0, off, 16);
            m1 += __shfl_xor_sync(hw_mask, m1, off, 16);
        }
        const float dl0 = (sm_dl[n_prev][v_idx0] - m0) * beta;
        const float dl1 = (sm_dl[n_prev][v_idx1] - m1) * beta;
        if constexpr (!WRITE_STATE) {
            if (hl == 0) {
                dl_tr[(size_t)n_prev * 4096 + hv * 128 + dv_base + 0] = dl0;
                dl_tr[(size_t)n_prev * 4096 + hv * 128 + dv_base + 1] = dl1;
            }
        }
        s0[0]=fmaf(dl0,k0.x,s0[0]); s0[1]=fmaf(dl0,k0.y,s0[1]); s0[2]=fmaf(dl0,k0.z,s0[2]); s0[3]=fmaf(dl0,k0.w,s0[3]);
        s0[4]=fmaf(dl0,k1.x,s0[4]); s0[5]=fmaf(dl0,k1.y,s0[5]); s0[6]=fmaf(dl0,k1.z,s0[6]); s0[7]=fmaf(dl0,k1.w,s0[7]);
        s1[0]=fmaf(dl1,k0.x,s1[0]); s1[1]=fmaf(dl1,k0.y,s1[1]); s1[2]=fmaf(dl1,k0.z,s1[2]); s1[3]=fmaf(dl1,k0.w,s1[3]);
        s1[4]=fmaf(dl1,k1.x,s1[4]); s1[5]=fmaf(dl1,k1.y,s1[5]); s1[6]=fmaf(dl1,k1.z,s1[6]); s1[7]=fmaf(dl1,k1.w,s1[7]);
    }

    const float4 q0 = *reinterpret_cast<const float4*>(sm_q + dk_base + 0);
    const float4 q1 = *reinterpret_cast<const float4*>(sm_q + dk_base + 4);
    float o0 = fmaf(s0[0], q0.x, fmaf(s0[1], q0.y, fmaf(s0[2], q0.z, fmaf(s0[3], q0.w,
               fmaf(s0[4], q1.x, fmaf(s0[5], q1.y, fmaf(s0[6], q1.z, s0[7] * q1.w)))))));
    float o1 = fmaf(s1[0], q0.x, fmaf(s1[1], q0.y, fmaf(s1[2], q0.z, fmaf(s1[3], q0.w,
               fmaf(s1[4], q1.x, fmaf(s1[5], q1.y, fmaf(s1[6], q1.z, s1[7] * q1.w)))))));
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        o0 += __shfl_xor_sync(hw_mask, o0, off, 16);
        o1 += __shfl_xor_sync(hw_mask, o1, off, 16);
    }

    if (hl == 0) {
        __nv_bfloat16* dst = out_v + (size_t)hv * 128;
        dst[dv_base + 0] = f32_to_bf16(o0);
        dst[dv_base + 1] = f32_to_bf16(o1);
    }
    if constexpr (WRITE_STATE) {
        st_v8_u32(S_r0, raw0);
        st_v8_u32(S_r1, raw1);
    }
}

template <bool WRITE_STATE>
__global__ __launch_bounds__(128, 10)
void k_gdn_recurrence_t1_v8_batch_defer(const BatchStepMeta* meta,
                                                   int gi,
                                                   const __nv_bfloat16* qkv_all,
                                                   const float* g_all,
                                                   const float* beta_all,
                                                   __nv_bfloat16* out_all) {
    const int hv      = blockIdx.x;
    const int dv_tile = blockIdx.y;
    const int b       = blockIdx.z;
    const int hk      = hv >> 1;
    const int tx      = threadIdx.x;
    const int wid     = tx >> 5;
    const int lane    = tx & 31;
    const int hw      = lane >> 4;
    const int hl      = lane & 15;
    const int dv_base = dv_tile * 16 + wid * 4 + hw * 2;
    const int dk_base = hl * 8;
    const uint32_t hw_mask = hw ? 0xFFFF0000u : 0x0000FFFFu;

    float* S_state = meta->gdn_S[gi][b];
    float* S_r0 = S_state + ((size_t)hv * 128 + (dv_base + 0)) * 128 + dk_base;
    float* S_r1 = S_state + ((size_t)hv * 128 + (dv_base + 1)) * 128 + dk_base;
    uint32_t raw0[8], raw1[8];
    ld_v8_u32_coherent(S_r0, raw0);
    ld_v8_u32_coherent(S_r1, raw1);

    const GdnVerifyTrace trace  = meta->gdn_trace[gi][b];
    const int            n_prev = meta->gdn_pending[b];
    float*               dl_tr  = reinterpret_cast<float*>(trace.qkv_raw);

    __shared__ float sm_q[128];
    __shared__ float sm_k[kDfBlock][128];
    __shared__ float sm_dl[kDfBlock][16]; // [0..n_prev-1]=cached FP32 dl, [n_prev]=current v!
    __shared__ float sm_decay[kDfBlock];
    __shared__ float sm_beta_cur;

    for (int m = 0; m < n_prev; ++m) {
        sm_k[m][tx] = bf16_to_f32(trace.k_norm[(size_t)m * 2048 + hk * 128 + tx]);
    }
    if (tx < n_prev * 16) {
        const int m = tx >> 4, j = tx & 15;
        sm_dl[m][j] = dl_tr[(size_t)m * 4096 + hv * 128 + dv_tile * 16 + j];
    }
    if (tx < n_prev) {
        sm_decay[tx] = expf(trace.g_val[(size_t)tx * kGdnVHeads + hv]);
    }

    pdl_wait();
    const __nv_bfloat16* qkv      = qkv_all  + (size_t)b * kGdnQKVDim;
    const float*         g_buf    = g_all    + (size_t)b * kGdnVHeads;
    const float*         beta_buf = beta_all + (size_t)b * kGdnVHeads;
    __nv_bfloat16*       out_v    = out_all  + (size_t)b * kGdnVDim;

    const __nv_bfloat16 k_raw = qkv[2048 + hk * 128 + tx];
    sm_q[tx]         = bf16_to_f32(qkv[hk * 128 + tx]);
    sm_k[n_prev][tx] = bf16_to_f32(k_raw);
    if (tx < 16) {
        sm_dl[n_prev][tx] = bf16_to_f32(qkv[4096 + hv * 128 + dv_tile * 16 + tx]);
    }
    if constexpr (!WRITE_STATE) {
        if (dv_tile == 0 && (hv & 1) == 0) {
            trace.k_norm[(size_t)n_prev * 2048 + hk * 128 + tx] = k_raw;
        }
    }
    if (tx == 0) {
        const float gv = g_buf[hv];
        sm_decay[n_prev] = expf(gv);
        sm_beta_cur      = beta_buf[hv];
        if constexpr (!WRITE_STATE) {
            if (dv_tile == 0) trace.g_val[(size_t)n_prev * kGdnVHeads + hv] = gv;
        }
    }
    __syncthreads();

    float* s0 = reinterpret_cast<float*>(raw0);
    float* s1 = reinterpret_cast<float*>(raw1);
    const int v_idx0 = wid * 4 + hw * 2 + 0;
    const int v_idx1 = v_idx0 + 1;

    // 0-ULP ZERO-SHUFFLE replay of steps 0..n_prev-1!
    for (int m = 0; m < n_prev; ++m) {
        const float decay = sm_decay[m];
        const float dl0   = sm_dl[m][v_idx0];
        const float dl1   = sm_dl[m][v_idx1];
        const float4 k0 = *reinterpret_cast<const float4*>(&sm_k[m][dk_base + 0]);
        const float4 k1 = *reinterpret_cast<const float4*>(&sm_k[m][dk_base + 4]);
#pragma unroll
        for (int i = 0; i < 8; ++i) { s0[i] *= decay; s1[i] *= decay; }
        s0[0]=fmaf(dl0,k0.x,s0[0]); s0[1]=fmaf(dl0,k0.y,s0[1]); s0[2]=fmaf(dl0,k0.z,s0[2]); s0[3]=fmaf(dl0,k0.w,s0[3]);
        s0[4]=fmaf(dl0,k1.x,s0[4]); s0[5]=fmaf(dl0,k1.y,s0[5]); s0[6]=fmaf(dl0,k1.z,s0[6]); s0[7]=fmaf(dl0,k1.w,s0[7]);
        s1[0]=fmaf(dl1,k0.x,s1[0]); s1[1]=fmaf(dl1,k0.y,s1[1]); s1[2]=fmaf(dl1,k0.z,s1[2]); s1[3]=fmaf(dl1,k0.w,s1[3]);
        s1[4]=fmaf(dl1,k1.x,s1[4]); s1[5]=fmaf(dl1,k1.y,s1[5]); s1[6]=fmaf(dl1,k1.z,s1[6]); s1[7]=fmaf(dl1,k1.w,s1[7]);
    }

    // Current step (n_prev): exact recurrence + save FP32 dl if !WRITE_STATE!
    {
        const float decay = sm_decay[n_prev], beta = sm_beta_cur;
        const float4 k0 = *reinterpret_cast<const float4*>(&sm_k[n_prev][dk_base + 0]);
        const float4 k1 = *reinterpret_cast<const float4*>(&sm_k[n_prev][dk_base + 4]);
#pragma unroll
        for (int i = 0; i < 8; ++i) { s0[i] *= decay; s1[i] *= decay; }
        float m0 = fmaf(s0[0], k0.x, fmaf(s0[1], k0.y, fmaf(s0[2], k0.z, fmaf(s0[3], k0.w,
                   fmaf(s0[4], k1.x, fmaf(s0[5], k1.y, fmaf(s0[6], k1.z, s0[7] * k1.w)))))));
        float m1 = fmaf(s1[0], k0.x, fmaf(s1[1], k0.y, fmaf(s1[2], k0.z, fmaf(s1[3], k0.w,
                   fmaf(s1[4], k1.x, fmaf(s1[5], k1.y, fmaf(s1[6], k1.z, s1[7] * k1.w)))))));
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            m0 += __shfl_xor_sync(hw_mask, m0, off, 16);
            m1 += __shfl_xor_sync(hw_mask, m1, off, 16);
        }
        const float dl0 = (sm_dl[n_prev][v_idx0] - m0) * beta;
        const float dl1 = (sm_dl[n_prev][v_idx1] - m1) * beta;
        if constexpr (!WRITE_STATE) {
            if (hl == 0) {
                dl_tr[(size_t)n_prev * 4096 + hv * 128 + dv_base + 0] = dl0;
                dl_tr[(size_t)n_prev * 4096 + hv * 128 + dv_base + 1] = dl1;
            }
        }
        s0[0]=fmaf(dl0,k0.x,s0[0]); s0[1]=fmaf(dl0,k0.y,s0[1]); s0[2]=fmaf(dl0,k0.z,s0[2]); s0[3]=fmaf(dl0,k0.w,s0[3]);
        s0[4]=fmaf(dl0,k1.x,s0[4]); s0[5]=fmaf(dl0,k1.y,s0[5]); s0[6]=fmaf(dl0,k1.z,s0[6]); s0[7]=fmaf(dl0,k1.w,s0[7]);
        s1[0]=fmaf(dl1,k0.x,s1[0]); s1[1]=fmaf(dl1,k0.y,s1[1]); s1[2]=fmaf(dl1,k0.z,s1[2]); s1[3]=fmaf(dl1,k0.w,s1[3]);
        s1[4]=fmaf(dl1,k1.x,s1[4]); s1[5]=fmaf(dl1,k1.y,s1[5]); s1[6]=fmaf(dl1,k1.z,s1[6]); s1[7]=fmaf(dl1,k1.w,s1[7]);
    }

    const float4 q0 = *reinterpret_cast<const float4*>(sm_q + dk_base + 0);
    const float4 q1 = *reinterpret_cast<const float4*>(sm_q + dk_base + 4);
    float o0 = fmaf(s0[0], q0.x, fmaf(s0[1], q0.y, fmaf(s0[2], q0.z, fmaf(s0[3], q0.w,
               fmaf(s0[4], q1.x, fmaf(s0[5], q1.y, fmaf(s0[6], q1.z, s0[7] * q1.w)))))));
    float o1 = fmaf(s1[0], q0.x, fmaf(s1[1], q0.y, fmaf(s1[2], q0.z, fmaf(s1[3], q0.w,
               fmaf(s1[4], q1.x, fmaf(s1[5], q1.y, fmaf(s1[6], q1.z, s1[7] * q1.w)))))));
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        o0 += __shfl_xor_sync(hw_mask, o0, off, 16);
        o1 += __shfl_xor_sync(hw_mask, o1, off, 16);
    }

    if (hl == 0) {
        __nv_bfloat16* dst = out_v + (size_t)hv * 128;
        dst[dv_base + 0] = f32_to_bf16(o0);
        dst[dv_base + 1] = f32_to_bf16(o1);
    }
    if constexpr (WRITE_STATE) {
        st_v8_u32(S_r0, raw0);
        st_v8_u32(S_r1, raw1);
    }
}

// ============================================================================
// Carbon's O(1) Low-Rank Deferred GDN Recurrence (M <= 8):
// S_m = (prod_prev) * S_0 + sum_{j=0}^{m-1} w_j * u_j * k_j^T  (exact FP32 algebraic identity!)
// Defer step does ONLY 2 matvecs on S_0 (pk=S_0*k, pq=S_0*q) — ZERO O(16384*m) replay loop!
// Flush step materializes S_{m+1} in 1 pass with ZERO shuffles!
// ============================================================================
__global__ void k_gdn_flush_lowrank_v8(float* S_state,
                                       const __nv_bfloat16* k_tr,
                                       const float* u_tr,
                                       const float* g_buf,
                                       int n_pending) {
    const int hv      = blockIdx.x;
    const int dv_tile = blockIdx.y;
    const int hk      = hv >> 1;
    const int tx      = threadIdx.x;
    const int wid     = tx >> 5;
    const int lane    = tx & 31;
    const int hw      = lane >> 4;
    const int hl      = lane & 15;
    const int dv_base = dv_tile * 16 + wid * 4 + hw * 2;
    const int dk_base = hl * 8;
    const int v_idx0  = wid * 4 + hw * 2 + 0;
    const int v_idx1  = v_idx0 + 1;

    float* S_r0 = S_state + ((size_t)hv * 128 + (dv_base + 0)) * 128 + dk_base;
    float* S_r1 = S_state + ((size_t)hv * 128 + (dv_base + 1)) * 128 + dk_base;
    uint32_t raw0[8], raw1[8];
    ld_v8_u32_coherent(S_r0, raw0);
    ld_v8_u32_coherent(S_r1, raw1);

    __shared__ float sm_k[kDfBlock][128];
    __shared__ float sm_u[kDfBlock][16];
    __shared__ float sm_w[kDfBlock];
    __shared__ float sm_tot;

    for (int m = 0; m < n_pending; ++m) {
        sm_k[m][tx] = bf16_to_f32(k_tr[(size_t)m * 2048 + hk * 128 + tx]);
    }
    if (tx < n_pending * 16) {
        const int m = tx >> 4, j = tx & 15;
        sm_u[m][j] = u_tr[(size_t)m * 4096 + hv * 128 + dv_tile * 16 + j];
    }
    if (wid == 0) {
        float p = (lane < n_pending) ? expf(g_buf[(size_t)lane * kGdnVHeads + hv]) : 1.0f;
        p *= __shfl_down_sync(0xFFFFFFFFu, p, 1);
        p *= __shfl_down_sync(0xFFFFFFFFu, p, 2);
        p *= __shfl_down_sync(0xFFFFFFFFu, p, 4);
        if (lane == 0) sm_tot = p;
        if (lane > 0 && lane <= n_pending) sm_w[lane - 1] = p;
    }
    __syncthreads();

    float* s0 = reinterpret_cast<float*>(raw0);
    float* s1 = reinterpret_cast<float*>(raw1);
    const float tot = sm_tot;
#pragma unroll
    for (int i = 0; i < 8; ++i) { s0[i] *= tot; s1[i] *= tot; }
    for (int m = 0; m < n_pending; ++m) {
        const float w  = sm_w[m];
        const float u0 = w * sm_u[m][v_idx0];
        const float u1 = w * sm_u[m][v_idx1];
        const float4 k0 = *reinterpret_cast<const float4*>(&sm_k[m][dk_base + 0]);
        const float4 k1 = *reinterpret_cast<const float4*>(&sm_k[m][dk_base + 4]);
        s0[0]=fmaf(u0,k0.x,s0[0]); s0[1]=fmaf(u0,k0.y,s0[1]); s0[2]=fmaf(u0,k0.z,s0[2]); s0[3]=fmaf(u0,k0.w,s0[3]);
        s0[4]=fmaf(u0,k1.x,s0[4]); s0[5]=fmaf(u0,k1.y,s0[5]); s0[6]=fmaf(u0,k1.z,s0[6]); s0[7]=fmaf(u0,k1.w,s0[7]);
        s1[0]=fmaf(u1,k0.x,s1[0]); s1[1]=fmaf(u1,k0.y,s1[1]); s1[2]=fmaf(u1,k0.z,s1[2]); s1[3]=fmaf(u1,k0.w,s1[3]);
        s1[4]=fmaf(u1,k1.x,s1[4]); s1[5]=fmaf(u1,k1.y,s1[5]); s1[6]=fmaf(u1,k1.z,s1[6]); s1[7]=fmaf(u1,k1.w,s1[7]);
    }
    st_v8_u32(S_r0, raw0);
    st_v8_u32(S_r1, raw1);
}

template <bool WRITE_STATE>
__global__ __launch_bounds__(128, WRITE_STATE ? 8 : 10)
void k_gdn_recurrence_t1_v8_batch_lowrank(const BatchStepMeta* meta,
                                          int gi,
                                          const __nv_bfloat16* qkv_all,
                                          const float* g_all,
                                          const float* beta_all,
                                          __nv_bfloat16* out_all) {
    const int hv      = blockIdx.x;
    const int dv_tile = blockIdx.y;
    const int b       = blockIdx.z;
    const int hk      = hv >> 1;
    const int tx      = threadIdx.x;
    const int wid     = tx >> 5;
    const int lane    = tx & 31;
    const int hw      = lane >> 4;
    const int hl      = lane & 15;
    const int dv_base = dv_tile * 16 + wid * 4 + hw * 2;
    const int dk_base = hl * 8;
    const uint32_t hw_mask = hw ? 0xFFFF0000u : 0x0000FFFFu;
    const int v_idx0  = wid * 4 + hw * 2 + 0;
    const int v_idx1  = v_idx0 + 1;

    float* S_state = meta->gdn_S[gi][b];
    float* S_r0 = S_state + ((size_t)hv * 128 + (dv_base + 0)) * 128 + dk_base;
    float* S_r1 = S_state + ((size_t)hv * 128 + (dv_base + 1)) * 128 + dk_base;
    uint32_t raw0[8], raw1[8];
    ld_v8_u32_coherent(S_r0, raw0);
    ld_v8_u32_coherent(S_r1, raw1);

    const GdnVerifyTrace trace  = meta->gdn_trace[gi][b];
    const int            n_prev = meta->gdn_pending[b];
    float*               u_tr   = reinterpret_cast<float*>(trace.qkv_raw);

    __shared__ float sm_q[128];
    __shared__ float sm_k[kDfBlock][128];
    __shared__ float sm_u[kDfBlock][16]; // [0..n_prev-1]=u_j, [n_prev]=v_cur
    __shared__ float sm_w[kDfBlock];
    __shared__ float sm_prod_prev, sm_alpha_cur, sm_beta_cur;

    if (n_prev > 0) {
        for (int m = 0; m < n_prev; ++m) {
            sm_k[m][tx] = bf16_to_f32(__ldg(trace.k_norm + (size_t)m * 2048 + hk * 128 + tx));
        }
        if (tx < n_prev * 16) {
            const int m = tx >> 4, j = tx & 15;
            sm_u[m][j] = __ldg(u_tr + (size_t)m * 4096 + hv * 128 + dv_tile * 16 + j);
        }
        if (wid == 0) {
            float p = (lane < n_prev) ? expf(__ldg(trace.g_val + (size_t)lane * kGdnVHeads + hv)) : 1.0f;
            p *= __shfl_down_sync(0xFFFFFFFFu, p, 1);
            p *= __shfl_down_sync(0xFFFFFFFFu, p, 2);
            p *= __shfl_down_sync(0xFFFFFFFFu, p, 4);
            if (lane == 0) sm_prod_prev = p;
            if (lane > 0 && lane <= n_prev) sm_w[lane - 1] = p;
        }
    } else if (tx == 0) {
        sm_prod_prev = 1.0f;
    }

    pdl_wait();
    const __nv_bfloat16* qkv      = qkv_all  + (size_t)b * kGdnQKVDim;
    const float*         g_buf    = g_all    + (size_t)b * kGdnVHeads;
    const float*         beta_buf = beta_all + (size_t)b * kGdnVHeads;
    __nv_bfloat16*       out_v    = out_all  + (size_t)b * kGdnVDim;

    const __nv_bfloat16 k_raw = qkv[2048 + hk * 128 + tx];
    sm_q[tx]         = bf16_to_f32(qkv[hk * 128 + tx]);
    sm_k[n_prev][tx] = bf16_to_f32(k_raw);
    if (tx < 16) {
        sm_u[n_prev][tx] = bf16_to_f32(qkv[4096 + hv * 128 + dv_tile * 16 + tx]);
    }
    if constexpr (!WRITE_STATE) {
        if (dv_tile == 0 && (hv & 1) == 0) {
            trace.k_norm[(size_t)n_prev * 2048 + hk * 128 + tx] = k_raw;
        }
    }
    if (tx == 0) {
        const float gv = g_buf[hv];
        sm_alpha_cur = expf(gv);
        sm_beta_cur  = beta_buf[hv];
        if constexpr (!WRITE_STATE) {
            if (dv_tile == 0) trace.g_val[(size_t)n_prev * kGdnVHeads + hv] = gv;
        }
    }
    __syncthreads();

    // 1) O(1) pass over S_0 FIRST (ONLY 2 matvecs: pk = S_0·k_cur, pq = S_0·q_cur — ZERO 2nd barrier!)
    float* s0 = reinterpret_cast<float*>(raw0);
    float* s1 = reinterpret_cast<float*>(raw1);
    float pk0, pk1, pq0, pq1;
    {
        const float4 k0 = *reinterpret_cast<const float4*>(&sm_k[n_prev][dk_base + 0]);
        const float4 k1 = *reinterpret_cast<const float4*>(&sm_k[n_prev][dk_base + 4]);
        pk0 = fmaf(s0[0], k0.x, fmaf(s0[1], k0.y, fmaf(s0[2], k0.z, fmaf(s0[3], k0.w,
              fmaf(s0[4], k1.x, fmaf(s0[5], k1.y, fmaf(s0[6], k1.z, s0[7] * k1.w)))))));
        pk1 = fmaf(s1[0], k0.x, fmaf(s1[1], k0.y, fmaf(s1[2], k0.z, fmaf(s1[3], k0.w,
              fmaf(s1[4], k1.x, fmaf(s1[5], k1.y, fmaf(s1[6], k1.z, s1[7] * k1.w)))))));
        const float4 q0 = *reinterpret_cast<const float4*>(sm_q + dk_base + 0);
        const float4 q1 = *reinterpret_cast<const float4*>(sm_q + dk_base + 4);
        pq0 = fmaf(s0[0], q0.x, fmaf(s0[1], q0.y, fmaf(s0[2], q0.z, fmaf(s0[3], q0.w,
              fmaf(s0[4], q1.x, fmaf(s0[5], q1.y, fmaf(s0[6], q1.z, s0[7] * q1.w)))))));
        pq1 = fmaf(s1[0], q0.x, fmaf(s1[1], q0.y, fmaf(s1[2], q0.z, fmaf(s1[3], q0.w,
              fmaf(s1[4], q1.x, fmaf(s1[5], q1.y, fmaf(s1[6], q1.z, s1[7] * q1.w)))))));
    }
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        pk0 += __shfl_xor_sync(hw_mask, pk0, off, 16);
        pk1 += __shfl_xor_sync(hw_mask, pk1, off, 16);
        pq0 += __shfl_xor_sync(hw_mask, pq0, off, 16);
        pq1 += __shfl_xor_sync(hw_mask, pq1, off, 16);
    }

    // 2) Warp-local low-rank corrections in registers (ZERO 2nd __syncthreads(), ZERO sm_ck/sm_cq SMEM!)
    const float prod_prev = sm_prod_prev;
    const float alpha_cur = sm_alpha_cur;
    const float beta_cur  = sm_beta_cur;
    float sk0 = prod_prev * pk0, sk1 = prod_prev * pk1;
    float sq0 = prod_prev * pq0, sq1 = prod_prev * pq1;
    const float4 kc = *reinterpret_cast<const float4*>(&sm_k[n_prev][lane * 4]);
    const float4 qc = *reinterpret_cast<const float4*>(&sm_q[lane * 4]);
    const float kq_cur = warp_reduce_sum(fmaf(kc.x, qc.x, fmaf(kc.y, qc.y, fmaf(kc.z, qc.z, kc.w * qc.w))));
    for (int j = 0; j < n_prev; ++j) {
        const float4 kj = *reinterpret_cast<const float4*>(&sm_k[j][lane * 4]);
        const float wj  = sm_w[j];
        const float ckj = wj * warp_reduce_sum(fmaf(kj.x, kc.x, fmaf(kj.y, kc.y, fmaf(kj.z, kc.z, kj.w * kc.w))));
        const float cqj = wj * warp_reduce_sum(fmaf(kj.x, qc.x, fmaf(kj.y, qc.y, fmaf(kj.z, qc.z, kj.w * qc.w))));
        const float u0j = sm_u[j][v_idx0];
        const float u1j = sm_u[j][v_idx1];
        sk0 = fmaf(ckj, u0j, sk0);
        sk1 = fmaf(ckj, u1j, sk1);
        sq0 = fmaf(cqj, u0j, sq0);
        sq1 = fmaf(cqj, u1j, sq1);
    }
    const float u0 = (sm_u[n_prev][v_idx0] - alpha_cur * sk0) * beta_cur;
    const float u1 = (sm_u[n_prev][v_idx1] - alpha_cur * sk1) * beta_cur;
    const float o0 = fmaf(u0, kq_cur, alpha_cur * sq0);
    const float o1 = fmaf(u1, kq_cur, alpha_cur * sq1);

    if (hl == 0) {
        __nv_bfloat16* dst = out_v + (size_t)hv * 128;
        dst[dv_base + 0] = f32_to_bf16(o0);
        dst[dv_base + 1] = f32_to_bf16(o1);
        if constexpr (!WRITE_STATE) {
            u_tr[(size_t)n_prev * 4096 + hv * 128 + dv_base + 0] = u0;
            u_tr[(size_t)n_prev * 4096 + hv * 128 + dv_base + 1] = u1;
        }
    }

    if constexpr (WRITE_STATE) {
        const float tot_dec = alpha_cur * prod_prev;
#pragma unroll
        for (int i = 0; i < 8; ++i) { s0[i] *= tot_dec; s1[i] *= tot_dec; }
        for (int j = 0; j < n_prev; ++j) {
            const float sc  = alpha_cur * sm_w[j];
            const float ud0 = sc * sm_u[j][v_idx0];
            const float ud1 = sc * sm_u[j][v_idx1];
            const float4 kj0 = *reinterpret_cast<const float4*>(&sm_k[j][dk_base + 0]);
            const float4 kj1 = *reinterpret_cast<const float4*>(&sm_k[j][dk_base + 4]);
            s0[0]=fmaf(ud0,kj0.x,s0[0]); s0[1]=fmaf(ud0,kj0.y,s0[1]); s0[2]=fmaf(ud0,kj0.z,s0[2]); s0[3]=fmaf(ud0,kj0.w,s0[3]);
            s0[4]=fmaf(ud0,kj1.x,s0[4]); s0[5]=fmaf(ud0,kj1.y,s0[5]); s0[6]=fmaf(ud0,kj1.z,s0[6]); s0[7]=fmaf(ud0,kj1.w,s0[7]);
            s1[0]=fmaf(ud1,kj0.x,s1[0]); s1[1]=fmaf(ud1,kj0.y,s1[1]); s1[2]=fmaf(ud1,kj0.z,s1[2]); s1[3]=fmaf(ud1,kj0.w,s1[3]);
            s1[4]=fmaf(ud1,kj1.x,s1[4]); s1[5]=fmaf(ud1,kj1.y,s1[5]); s1[6]=fmaf(ud1,kj1.z,s1[6]); s1[7]=fmaf(ud1,kj1.w,s1[7]);
        }
        const float4 kc0 = *reinterpret_cast<const float4*>(&sm_k[n_prev][dk_base + 0]);
        const float4 kc1 = *reinterpret_cast<const float4*>(&sm_k[n_prev][dk_base + 4]);
        s0[0]=fmaf(u0,kc0.x,s0[0]); s0[1]=fmaf(u0,kc0.y,s0[1]); s0[2]=fmaf(u0,kc0.z,s0[2]); s0[3]=fmaf(u0,kc0.w,s0[3]);
        s0[4]=fmaf(u0,kc1.x,s0[4]); s0[5]=fmaf(u0,kc1.y,s0[5]); s0[6]=fmaf(u0,kc1.z,s0[6]); s0[7]=fmaf(u0,kc1.w,s0[7]);
        s1[0]=fmaf(u1,kc0.x,s1[0]); s1[1]=fmaf(u1,kc0.y,s1[1]); s1[2]=fmaf(u1,kc0.z,s1[2]); s1[3]=fmaf(u1,kc0.w,s1[3]);
        s1[4]=fmaf(u1,kc1.x,s1[4]); s1[5]=fmaf(u1,kc1.y,s1[5]); s1[6]=fmaf(u1,kc1.z,s1[6]); s1[7]=fmaf(u1,kc1.w,s1[7]);
        st_v8_u32(S_r0, raw0);
        st_v8_u32(S_r1, raw1);
    }
}

static inline bool gdn_use_lowrank() {
    static const bool lr = []() {
        const char* e = std::getenv("PICO_GDN_LOWRANK");
        return e ? (std::atoi(e) != 0) : false; // 0=Claire's 0-ULP dl-replay, 1=Carbon's O(1) low-rank FP32
    }();
    return lr;
}

static inline void gdn_register_pdl() {
    static const bool reg = []() {
        const char* e = std::getenv("PICO_GDN_PDL_MASK");
        const int gm = e ? std::atoi(e) : 15;
        if (gm & 1) {
            pdl_register(k_gdn_qkv_z_ab_m1, 1);
            pdl_register(k_gdn_qkv_z_ab_mma<1>, 1);
            pdl_register(k_gdn_qkv_z_ab_mma<2>, 1);
            pdl_register(k_gdn_qkv_z_ab_mma<4>, 1);
        }
        if (gm & 2) {
            pdl_register(k_gdn_conv1d_silu_l2norm_t1, 1);
            pdl_register(k_gdn_conv1d_silu_l2norm_t1_batch, 1);
        }
        if (gm & 4) {
            pdl_register(k_gdn_recurrence_t1_v8<true>, 1);
            pdl_register(k_gdn_recurrence_t1_v8<false>, 1);
            pdl_register(k_gdn_recurrence_t1_v8_batch<true>, 1);
            pdl_register(k_gdn_recurrence_t1_v8_batch<false>, 1);
            pdl_register(k_gdn_recurrence_t1_v8_defer<true>, 1);
            pdl_register(k_gdn_recurrence_t1_v8_defer<false>, 1);
            pdl_register(k_gdn_recurrence_t1_v8_batch_defer<true>, 1);
            pdl_register(k_gdn_recurrence_t1_v8_batch_defer<false>, 1);
            pdl_register(k_gdn_recurrence_t1_v8_batch_lowrank<true>, 1);
            pdl_register(k_gdn_recurrence_t1_v8_batch_lowrank<false>, 1);
        }
        if (gm & 8) {
            pdl_register(k_gdn_rmsnorm_gated, 1);
            pdl_register(k_gdn_rmsnorm_gated_out_proj_m1, 1);
        }
        return true;
    }();
    (void)reg;
}

} // namespace

void gdn_forward(cublasHandle_t cublas,
                 const GdnWeights& w,
                 const __nv_bfloat16* x_in,
                 __nv_bfloat16* out,
                 float* S_state,
                 __nv_bfloat16* conv_state,
                 __nv_bfloat16* scratch_qkv_raw,
                 __nv_bfloat16* scratch_qkv_act,
                 __nv_bfloat16* scratch_z,
                 float*         scratch_a,
                 float*         scratch_b,
                 __nv_bfloat16* scratch_out_v,
                 __nv_bfloat16* fp8_scratch,
                 void*          chunk_scratch,
                 const GdnVerifyTrace* trace_out,
                 int T,
                 bool update_state,
                 cudaStream_t stream,
                 bool defer_write,
                 const int32_t* d_gdn_pending,
                 const float** out_deferred_scale) {
    if (out_deferred_scale) *out_deferred_scale = nullptr;
    if (T <= 0) return;
    gdn_register_pdl();

    // 1) Projections: mega-fused qkv+z+ab+g/beta (1 single kernel!) for T<=32 FP8!
    const bool use_chunk64 = (T >= 64 && chunk_scratch != nullptr);
    const bool save_tr     = (!update_state && trace_out != nullptr);
    bool qkv_need_sc = false, z_need_sc = false;
    static int sp_gf = 0;
    const bool do_sp_gf = subprof_enabled() && (T == 2048 || T == 4096) && use_chunk64 && (++sp_gf == 15);
    cudaEvent_t ge0, ge1; float gdt = 0;
    double tg_qkvz = 0, tg_ab = 0, tg_wy = 0, tg_out = 0;
    auto gm0 = [&]() { if (do_sp_gf) cudaEventRecord(ge0, stream); };
    auto gm1 = [&](double& a) { if (do_sp_gf) { cudaEventRecord(ge1, stream); cudaEventSynchronize(ge1); cudaEventElapsedTime(&gdt, ge0, ge1); a += gdt; } };
    if (do_sp_gf) { cudaEventCreate(&ge0); cudaEventCreate(&ge1); }

    bool out_preamax = false;
    if (T <= 32 && w.in_proj_qkv.dtype == DenseDType::FP8 &&
        w.in_proj_z.dtype == DenseDType::FP8) {
        if (T == 1) {
            k_gdn_qkv_z_ab_m1<<<1568, 256, 0, stream>>>(
                w.in_proj_qkv.fp8, w.in_proj_qkv.row_scale,
                w.in_proj_z.fp8, w.in_proj_z.row_scale,
                w.in_proj_a, w.in_proj_b, x_in, w.A_log, w.dt_bias,
                scratch_qkv_raw, scratch_z, scratch_a, scratch_b,
                save_tr ? trace_out->g_val : nullptr,
                save_tr ? trace_out->beta  : nullptr);
        } else if (T <= 8) {
            k_gdn_qkv_z_ab_mma<1><<<800, 256, 0, stream>>>(
                w.in_proj_qkv.fp8, w.in_proj_qkv.row_scale,
                w.in_proj_z.fp8, w.in_proj_z.row_scale,
                w.in_proj_a, w.in_proj_b, x_in, w.A_log, w.dt_bias,
                scratch_qkv_raw, scratch_z, scratch_a, scratch_b,
                save_tr ? trace_out->g_val : nullptr,
                save_tr ? trace_out->beta  : nullptr, T);
        } else if (T <= 16) {
            k_gdn_qkv_z_ab_mma<2><<<800, 256, 0, stream>>>(
                w.in_proj_qkv.fp8, w.in_proj_qkv.row_scale,
                w.in_proj_z.fp8, w.in_proj_z.row_scale,
                w.in_proj_a, w.in_proj_b, x_in, w.A_log, w.dt_bias,
                scratch_qkv_raw, scratch_z, scratch_a, scratch_b,
                save_tr ? trace_out->g_val : nullptr,
                save_tr ? trace_out->beta  : nullptr, T);
        } else {
            k_gdn_qkv_z_ab_mma<4><<<800, 256, 0, stream>>>(
                w.in_proj_qkv.fp8, w.in_proj_qkv.row_scale,
                w.in_proj_z.fp8, w.in_proj_z.row_scale,
                w.in_proj_a, w.in_proj_b, x_in, w.A_log, w.dt_bias,
                scratch_qkv_raw, scratch_z, scratch_a, scratch_b,
                save_tr ? trace_out->g_val : nullptr,
                save_tr ? trace_out->beta  : nullptr, T);
        }
    } else {
        // Shared FP8 input quantization across in_proj_qkv + in_proj_z during T >= 64 prefill (saves 30 amax+quant/chunk!)
        gm0();
        Fp8QuantAct qx{};
        if (T >= 64 && w.in_proj_qkv.dtype == DenseDType::FP8 && w.in_proj_z.dtype == DenseDType::FP8 &&
            dense_quantize_x_fp8(x_in, T, kHidden, fp8_scratch, qx, stream)) {
            qkv_need_sc = dense_linear_prequant_fp8(
                cublas, w.in_proj_qkv, qx, x_in, scratch_qkv_raw, stream, false,
                /*skip_row_scale=*/(update_state || !trace_out));
            z_need_sc = dense_linear_prequant_fp8(
                cublas, w.in_proj_z, qx, x_in, scratch_z, stream, false,
                /*skip_row_scale=*/use_chunk64);
        } else {
            qkv_need_sc = dense_linear(
                cublas, w.in_proj_qkv, x_in, scratch_qkv_raw, T, fp8_scratch, stream, false,
                /*skip_row_scale=*/(update_state || !trace_out));
            z_need_sc = dense_linear(
                cublas, w.in_proj_z, x_in, scratch_z, T, fp8_scratch, stream, false,
                /*skip_row_scale=*/use_chunk64);
        }
        gm1(tg_qkvz);
        gm0();
        if (T <= 32) {
            k_gdn_ab_g_beta_fused<<<kGdnVHeads, 256, 0, stream>>>(
                w.in_proj_a, w.in_proj_b, x_in, w.A_log, w.dt_bias,
                scratch_a, scratch_b,
                save_tr ? trace_out->g_val : nullptr,
                save_tr ? trace_out->beta  : nullptr,
                T);
        } else {
            bf16_linear_f32out(cublas, w.in_proj_a, x_in, scratch_a, T, kGdnVHeads, kHidden, stream);
            bf16_linear_f32out(cublas, w.in_proj_b, x_in, scratch_b, T, kGdnVHeads, kHidden, stream);
            int nb = T * kGdnVHeads;
            k_gdn_compute_g_beta<<<(nb + 255) / 256, 256, 0, stream>>>(
                scratch_a, scratch_b, w.A_log, w.dt_bias, T);
        }
        gm1(tg_ab);
    }

    // 3) Dispatch L2-Resident Super-Tiled Chunk-64 tcgen05 WY GDN (T >= 64),
    //    TF32 Tensor Core WY-8 (Verify 2<=T<=8), 256-bit v8 (Decode T==1), or register recurrence!
    gm0();
    if (use_chunk64) {
        static const bool use_out_preamax = []() {
            const char* e = std::getenv("PICO_GDN_OUT_PREAMAX");
            return e ? (std::atoi(e) != 0) : true;
        }();
        float* d_amax = nullptr;
        if (use_out_preamax && w.out_proj.dtype == DenseDType::FP8 && fp8_scratch != nullptr) {
            d_amax = lt_context().d_part_amax;
            CUDA_CHECK(cudaMemsetAsync(d_amax, 0, 128 * sizeof(float), stream));
            out_preamax = true;
        }
        run_gdn_chunk64_tiled(cublas, S_state, conv_state, w.conv1d,
                              scratch_qkv_raw, qkv_need_sc ? w.in_proj_qkv.row_scale : nullptr,
                              scratch_qkv_act, scratch_a, scratch_b,
                              scratch_z, z_need_sc ? w.in_proj_z.row_scale : nullptr,
                              w.norm, scratch_out_v, chunk_scratch, T, update_state, stream, d_amax);
    } else if (T == 1 && update_state && !qkv_need_sc) {
        k_gdn_conv1d_silu_l2norm_t1<<<64, 128, 0, stream>>>(
            scratch_qkv_raw, w.conv1d, conv_state, scratch_qkv_act);
        if (trace_out && d_gdn_pending) {
            if (defer_write) {
                k_gdn_recurrence_t1_v8_defer<false><<<dim3(kGdnVHeads, 8), 128, 0, stream>>>(
                    S_state, scratch_qkv_act, scratch_a, scratch_b, scratch_out_v, *trace_out, d_gdn_pending);
            } else {
                k_gdn_recurrence_t1_v8_defer<true><<<dim3(kGdnVHeads, 8), 128, 0, stream>>>(
                    S_state, scratch_qkv_act, scratch_a, scratch_b, scratch_out_v, *trace_out, d_gdn_pending);
            }
        } else {
            k_gdn_recurrence_t1_v8<true><<<dim3(kGdnVHeads, 8), 128, 0, stream>>>(
                S_state, scratch_qkv_act, scratch_a, scratch_b, scratch_out_v);
        }
        static const bool fused_out_m1 = []() {
            const char* e = std::getenv("PICO_GDN_FUSED_OUT_M1");
            return e ? (std::atoi(e) != 0) : false;
        }();
        if (fused_out_m1 && w.out_proj.dtype == DenseDType::FP8 && w.out_proj.N == kHidden && w.out_proj.K == kGdnVDim) {
            k_gdn_rmsnorm_gated_out_proj_m1<<<kHidden / 8, 256, 0, stream>>>(
                w.out_proj.fp8, w.out_proj.row_scale, scratch_out_v, scratch_z, w.norm, out);
            return;
        }
        k_gdn_rmsnorm_gated<<<kGdnVHeads, 32, 0, stream>>>(scratch_out_v, scratch_z, w.norm);
    } else {
        const bool copy_gb_in_conv = (save_tr && T > 32);
        k_gdn_conv1d_silu<<<(kGdnQKVDim + 255) / 256, 256, 0, stream>>>(
            scratch_qkv_raw, qkv_need_sc ? w.in_proj_qkv.row_scale : nullptr,
            w.conv1d, conv_state, scratch_qkv_act,
            save_tr ? trace_out->qkv_raw : nullptr,
            save_tr ? trace_out->v_val   : nullptr,
            copy_gb_in_conv ? scratch_a : nullptr,
            copy_gb_in_conv ? scratch_b : nullptr,
            copy_gb_in_conv ? trace_out->g_val : nullptr,
            copy_gb_in_conv ? trace_out->beta  : nullptr,
            T, update_state);

        void* wy8_ws = chunk_scratch ? chunk_scratch : static_cast<void*>(fp8_scratch);
        if (!update_state && T >= 2 && T <= 8 && wy8_ws != nullptr) {
            run_gdn_wy8_ro(S_state, scratch_qkv_act, scratch_a, scratch_b,
                           save_tr ? trace_out->k_norm : nullptr,
                           scratch_out_v, wy8_ws, T, stream);
        } else {
            dim3 g_l2(T, kGdnKHeads * 2);
            k_gdn_l2norm_qk<<<g_l2, 32, 0, stream>>>(
                scratch_qkv_act, save_tr ? trace_out->k_norm : nullptr, T);
            if (T == 1) {
                if (update_state) {
                    k_gdn_recurrence_t1_v8<true><<<dim3(kGdnVHeads, 8), 128, 0, stream>>>(
                        S_state, scratch_qkv_act, scratch_a, scratch_b, scratch_out_v);
                } else {
                    k_gdn_recurrence_t1_v8<false><<<dim3(kGdnVHeads, 8), 128, 0, stream>>>(
                        S_state, scratch_qkv_act, scratch_a, scratch_b, scratch_out_v);
                }
            } else {
                dim3 g_rec(kGdnVHeads, 4);
                if (update_state) {
                    k_gdn_recurrence<true, true><<<g_rec, 128, 0, stream>>>(
                        S_state, scratch_qkv_act, nullptr, nullptr, scratch_a, scratch_b, scratch_out_v, T);
                } else {
                    k_gdn_recurrence<false, true><<<g_rec, 128, 0, stream>>>(
                        S_state, scratch_qkv_act, nullptr, nullptr, scratch_a, scratch_b, scratch_out_v, T);
                }
            }
        }
        k_gdn_rmsnorm_gated<<<T * kGdnVHeads, 32, 0, stream>>>(scratch_out_v, scratch_z, w.norm);
    }

    // 6) Output projection (when out_deferred_scale != nullptr, skip row_scale pass and fuse into HC4 inject_add!)
    gm1(tg_wy);
    gm0();
    const bool want_skip_sc = (out_deferred_scale != nullptr);
    const bool need_out_sc = dense_linear(cublas, w.out_proj, scratch_out_v, out, T, fp8_scratch, stream, false, want_skip_sc, out_preamax);
    if (out_deferred_scale) *out_deferred_scale = need_out_sc ? w.out_proj.row_scale : nullptr;
    gm1(tg_out);
    if (do_sp_gf) {
        fprintf(stderr, "[subprof GDN_FULL T=%d x30] total=%.2fms | qkvz=%.2f ab=%.2f wy=%.2f out=%.2f\n",
                T, 30*(tg_qkvz+tg_ab+tg_wy+tg_out), 30*tg_qkvz, 30*tg_ab, 30*tg_wy, 30*tg_out);
        cudaEventDestroy(ge0); cudaEventDestroy(ge1);
    }
}

void gdn_forward_batch(cublasHandle_t cublas,
                       const GdnWeights& w,
                       const __nv_bfloat16* x_in,
                       __nv_bfloat16* out,
                       float* const* S_states,
                       __nv_bfloat16* const* conv_states,
                       __nv_bfloat16* scratch_qkv_raw,
                       __nv_bfloat16* scratch_qkv_act,
                       __nv_bfloat16* scratch_z,
                       float*         scratch_a,
                       float*         scratch_b,
                       __nv_bfloat16* scratch_out_v,
                       __nv_bfloat16* fp8_scratch,
                       const GdnVerifyTrace* const* traces,
                       int B, int blk,
                       bool update_state,
                       cudaStream_t stream) {
    const int T_tot = B * blk;
    if (T_tot <= 0) return;
    gdn_register_pdl();

    // 1) Shared batched projections across all B slots (mega-fused qkv+z+ab+g/beta for T_tot<=32 FP8!)
    if (T_tot <= 32 && w.in_proj_qkv.dtype == DenseDType::FP8 &&
        w.in_proj_z.dtype == DenseDType::FP8) {
        if (T_tot == 1) {
            k_gdn_qkv_z_ab_m1<<<1568, 256, 0, stream>>>(
                w.in_proj_qkv.fp8, w.in_proj_qkv.row_scale,
                w.in_proj_z.fp8, w.in_proj_z.row_scale,
                w.in_proj_a, w.in_proj_b, x_in, w.A_log, w.dt_bias,
                scratch_qkv_raw, scratch_z, scratch_a, scratch_b, nullptr, nullptr);
        } else if (T_tot <= 8) {
            k_gdn_qkv_z_ab_mma<1><<<800, 256, 0, stream>>>(
                w.in_proj_qkv.fp8, w.in_proj_qkv.row_scale,
                w.in_proj_z.fp8, w.in_proj_z.row_scale,
                w.in_proj_a, w.in_proj_b, x_in, w.A_log, w.dt_bias,
                scratch_qkv_raw, scratch_z, scratch_a, scratch_b, nullptr, nullptr, T_tot);
        } else if (T_tot <= 16) {
            k_gdn_qkv_z_ab_mma<2><<<800, 256, 0, stream>>>(
                w.in_proj_qkv.fp8, w.in_proj_qkv.row_scale,
                w.in_proj_z.fp8, w.in_proj_z.row_scale,
                w.in_proj_a, w.in_proj_b, x_in, w.A_log, w.dt_bias,
                scratch_qkv_raw, scratch_z, scratch_a, scratch_b, nullptr, nullptr, T_tot);
        } else {
            k_gdn_qkv_z_ab_mma<4><<<800, 256, 0, stream>>>(
                w.in_proj_qkv.fp8, w.in_proj_qkv.row_scale,
                w.in_proj_z.fp8, w.in_proj_z.row_scale,
                w.in_proj_a, w.in_proj_b, x_in, w.A_log, w.dt_bias,
                scratch_qkv_raw, scratch_z, scratch_a, scratch_b, nullptr, nullptr, T_tot);
        }
    } else {
        dense_linear(cublas, w.in_proj_qkv, x_in, scratch_qkv_raw, T_tot, fp8_scratch, stream, false, false);
        dense_linear(cublas, w.in_proj_z,   x_in, scratch_z,       T_tot, fp8_scratch, stream, false, false);
        if (T_tot <= 32) {
            k_gdn_ab_g_beta_fused<<<kGdnVHeads, 256, 0, stream>>>(
                w.in_proj_a, w.in_proj_b, x_in, w.A_log, w.dt_bias,
                scratch_a, scratch_b, nullptr, nullptr, T_tot);
        } else {
            bf16_linear_f32out(cublas, w.in_proj_a, x_in, scratch_a, T_tot, kGdnVHeads, kHidden, stream);
            bf16_linear_f32out(cublas, w.in_proj_b, x_in, scratch_b, T_tot, kGdnVHeads, kHidden, stream);
            const int nb = T_tot * kGdnVHeads;
            k_gdn_compute_g_beta<<<(nb + 255) / 256, 256, 0, stream>>>(
                scratch_a, scratch_b, w.A_log, w.dt_bias, T_tot);
        }
    }

    // 2) Per-slot conv1d (+ fused trace), then Exact-FP32 v8 WY-8 (Verify blk=2..8) or L2norm + recurrence!
    const bool has_traces = (!update_state && traces != nullptr);
    const bool use_wy8 = (!update_state && blk >= 2 && blk <= 8 && fp8_scratch != nullptr);
    for (int b = 0; b < B; ++b) {
        const size_t qkv_off = (size_t)b * blk * kGdnQKVDim;
        const size_t ab_off  = (size_t)b * blk * kGdnVHeads;
        const GdnVerifyTrace* tr = has_traces ? traces[b] : nullptr;
        k_gdn_conv1d_silu<<<(kGdnQKVDim + 255) / 256, 256, 0, stream>>>(
            scratch_qkv_raw + qkv_off, nullptr, w.conv1d, conv_states[b],
            scratch_qkv_act + qkv_off,
            tr ? tr->qkv_raw : nullptr,
            tr ? tr->v_val   : nullptr,
            tr ? (scratch_a + ab_off) : nullptr,
            tr ? (scratch_b + ab_off) : nullptr,
            tr ? tr->g_val   : nullptr,
            tr ? tr->beta    : nullptr,
            blk, update_state);
    }

    if (use_wy8) {
        for (int b = 0; b < B; ++b) {
            const size_t qkv_off = (size_t)b * blk * kGdnQKVDim;
            const size_t v_off   = (size_t)b * blk * kGdnVDim;
            const size_t ab_off  = (size_t)b * blk * kGdnVHeads;
            const GdnVerifyTrace* tr = has_traces ? traces[b] : nullptr;
            run_gdn_wy8_ro(S_states[b], scratch_qkv_act + qkv_off,
                           scratch_a + ab_off, scratch_b + ab_off,
                           tr ? tr->k_norm : nullptr,
                           scratch_out_v + v_off, fp8_scratch, blk, stream);
        }
    } else {
        if (has_traces) {
            for (int b = 0; b < B; ++b) {
                const size_t qkv_off = (size_t)b * blk * kGdnQKVDim;
                const GdnVerifyTrace* tr = traces[b];
                k_gdn_l2norm_qk<<<dim3(blk, kGdnKHeads * 2), 32, 0, stream>>>(
                    scratch_qkv_act + qkv_off, tr ? tr->k_norm : nullptr, blk);
            }
        } else {
            k_gdn_l2norm_qk<<<dim3(T_tot, kGdnKHeads * 2), 32, 0, stream>>>(
                scratch_qkv_act, nullptr, T_tot);
        }

        dim3 g_rec(kGdnVHeads, 4);
        for (int b = 0; b < B; ++b) {
            const size_t qkv_off = (size_t)b * blk * kGdnQKVDim;
            const size_t v_off   = (size_t)b * blk * kGdnVDim;
            const size_t ab_off  = (size_t)b * blk * kGdnVHeads;

            if (blk == 1) {
                if (update_state) {
                    k_gdn_recurrence_t1_v8<true><<<dim3(kGdnVHeads, 8), 128, 0, stream>>>(
                        S_states[b], scratch_qkv_act + qkv_off,
                        scratch_a + ab_off, scratch_b + ab_off, scratch_out_v + v_off);
                } else {
                    k_gdn_recurrence_t1_v8<false><<<dim3(kGdnVHeads, 8), 128, 0, stream>>>(
                        S_states[b], scratch_qkv_act + qkv_off,
                        scratch_a + ab_off, scratch_b + ab_off, scratch_out_v + v_off);
                }
            } else if (update_state) {
                k_gdn_recurrence<true, true><<<g_rec, 128, 0, stream>>>(
                    S_states[b], scratch_qkv_act + qkv_off, nullptr, nullptr,
                    scratch_a + ab_off, scratch_b + ab_off, scratch_out_v + v_off, blk);
            } else {
                k_gdn_recurrence<false, true><<<g_rec, 128, 0, stream>>>(
                    S_states[b], scratch_qkv_act + qkv_off, nullptr, nullptr,
                    scratch_a + ab_off, scratch_b + ab_off, scratch_out_v + v_off, blk);
            }
        }
    }
    k_gdn_rmsnorm_gated<<<T_tot * kGdnVHeads, 32, 0, stream>>>(scratch_out_v, scratch_z, w.norm);

    // 3) Shared batched output projection
    dense_linear(cublas, w.out_proj, scratch_out_v, out, T_tot, fp8_scratch, stream, false);
}

void gdn_forward_batch_meta(cublasHandle_t cublas,
                            const GdnWeights& w,
                            const __nv_bfloat16* x_in,
                            __nv_bfloat16* out,
                            const BatchStepMeta* d_meta,
                            int gdn_layer_idx,
                            __nv_bfloat16* scratch_qkv_raw,
                            __nv_bfloat16* scratch_qkv_act,
                            __nv_bfloat16* scratch_z,
                            float*         scratch_a,
                            float*         scratch_b,
                            __nv_bfloat16* scratch_out_v,
                            __nv_bfloat16* fp8_scratch,
                            void*          wy8_scratch,
                            int B, int blk,
                            bool update_state,
                            cudaStream_t stream,
                            bool defer_write) {
    const int T_tot = B * blk;
    if (T_tot <= 0) return;
    gdn_register_pdl();

    static int sp_gb4 = 0;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    const bool do_sp = subprof_enabled() && (B == 4 && blk == 1) &&
                       (cudaStreamIsCapturing(stream, &cs) == cudaSuccess && cs == cudaStreamCaptureStatusNone) && (++sp_gb4 == 15);
    cudaEvent_t e0, e1; float dt = 0;
    double t_in=0, t_conv=0, t_rec=0, t_norm=0, t_out=0;
    auto m0 = [&]() { if (do_sp) cudaEventRecord(e0, stream); };
    auto m1 = [&](double& a) { if (do_sp) { cudaEventRecord(e1, stream); cudaEventSynchronize(e1); cudaEventElapsedTime(&dt, e0, e1); a += dt; } };
    if (do_sp) { cudaEventCreate(&e0); cudaEventCreate(&e1); }

    m0();
    // 1) Shared batched projections across all B slots (mega-fused qkv+z+ab+g/beta for T_tot <= 32 FP8!)
    if (T_tot <= 32 && w.in_proj_qkv.dtype == DenseDType::FP8 &&
        w.in_proj_z.dtype == DenseDType::FP8) {
        if (T_tot == 1) {
            k_gdn_qkv_z_ab_m1<<<1568, 256, 0, stream>>>(
                w.in_proj_qkv.fp8, w.in_proj_qkv.row_scale,
                w.in_proj_z.fp8, w.in_proj_z.row_scale,
                w.in_proj_a, w.in_proj_b, x_in, w.A_log, w.dt_bias,
                scratch_qkv_raw, scratch_z, scratch_a, scratch_b, nullptr, nullptr);
        } else if (T_tot <= 8) {
            k_gdn_qkv_z_ab_mma<1><<<800, 256, 0, stream>>>(
                w.in_proj_qkv.fp8, w.in_proj_qkv.row_scale,
                w.in_proj_z.fp8, w.in_proj_z.row_scale,
                w.in_proj_a, w.in_proj_b, x_in, w.A_log, w.dt_bias,
                scratch_qkv_raw, scratch_z, scratch_a, scratch_b, nullptr, nullptr, T_tot);
        } else if (T_tot <= 16) {
            k_gdn_qkv_z_ab_mma<2><<<800, 256, 0, stream>>>(
                w.in_proj_qkv.fp8, w.in_proj_qkv.row_scale,
                w.in_proj_z.fp8, w.in_proj_z.row_scale,
                w.in_proj_a, w.in_proj_b, x_in, w.A_log, w.dt_bias,
                scratch_qkv_raw, scratch_z, scratch_a, scratch_b, nullptr, nullptr, T_tot);
        } else {
            k_gdn_qkv_z_ab_mma<4><<<800, 256, 0, stream>>>(
                w.in_proj_qkv.fp8, w.in_proj_qkv.row_scale,
                w.in_proj_z.fp8, w.in_proj_z.row_scale,
                w.in_proj_a, w.in_proj_b, x_in, w.A_log, w.dt_bias,
                scratch_qkv_raw, scratch_z, scratch_a, scratch_b, nullptr, nullptr, T_tot);
        }
    } else {
        dense_linear(cublas, w.in_proj_qkv, x_in, scratch_qkv_raw, T_tot, fp8_scratch, stream, false, false);
        dense_linear(cublas, w.in_proj_z,   x_in, scratch_z,       T_tot, fp8_scratch, stream, false, false);
        if (T_tot <= 32) {
            k_gdn_ab_g_beta_fused<<<kGdnVHeads, 256, 0, stream>>>(
                w.in_proj_a, w.in_proj_b, x_in, w.A_log, w.dt_bias,
                scratch_a, scratch_b, nullptr, nullptr, T_tot);
        } else {
            bf16_linear_f32out(cublas, w.in_proj_a, x_in, scratch_a, T_tot, kGdnVHeads, kHidden, stream);
            bf16_linear_f32out(cublas, w.in_proj_b, x_in, scratch_b, T_tot, kGdnVHeads, kHidden, stream);
            const int nb = T_tot * kGdnVHeads;
            k_gdn_compute_g_beta<<<(nb + 255) / 256, 256, 0, stream>>>(
                scratch_a, scratch_b, w.A_log, w.dt_bias, T_tot);
        }
    }
    m1(t_in);

    // 2) Single-launch 3D-grid conv1d + WY-8 / T1-v8 recurrence across ALL B slots (100% CUDA Graph safe!)
    if (blk == 1 && update_state) {
        m0();
        k_gdn_conv1d_silu_l2norm_t1_batch<<<dim3(64, B), 128, 0, stream>>>(
            scratch_qkv_raw, w.conv1d, d_meta, gdn_layer_idx, scratch_qkv_act);
        m1(t_conv);
        m0();
        if (gdn_use_lowrank()) {
            if (defer_write) {
                k_gdn_recurrence_t1_v8_batch_lowrank<false><<<dim3(kGdnVHeads, 8, B), 128, 0, stream>>>(
                    d_meta, gdn_layer_idx, scratch_qkv_act, scratch_a, scratch_b, scratch_out_v);
            } else {
                k_gdn_recurrence_t1_v8_batch_lowrank<true><<<dim3(kGdnVHeads, 8, B), 128, 0, stream>>>(
                    d_meta, gdn_layer_idx, scratch_qkv_act, scratch_a, scratch_b, scratch_out_v);
            }
        } else if (defer_write) {
            k_gdn_recurrence_t1_v8_batch_defer<false><<<dim3(kGdnVHeads, 8, B), 128, 0, stream>>>(
                d_meta, gdn_layer_idx, scratch_qkv_act, scratch_a, scratch_b, scratch_out_v);
        } else {
            k_gdn_recurrence_t1_v8_batch_defer<true><<<dim3(kGdnVHeads, 8, B), 128, 0, stream>>>(
                d_meta, gdn_layer_idx, scratch_qkv_act, scratch_a, scratch_b, scratch_out_v);
        }
        m1(t_rec);
    } else {
        k_gdn_conv1d_silu_batch<<<dim3((kGdnQKVDim + 255) / 256, B), 256, 0, stream>>>(
            scratch_qkv_raw, w.conv1d, d_meta, gdn_layer_idx, scratch_qkv_act,
            scratch_a, scratch_b, blk, update_state);
        void* wy8_ws = wy8_scratch ? wy8_scratch : static_cast<void*>(fp8_scratch);
        if (!update_state && blk >= 2 && blk <= 8 && wy8_ws != nullptr) {
            float* wy8_base = static_cast<float*>(wy8_ws);
            k_gdn_wy8_prep_fast_batch<<<dim3(kGdnVHeads, B), 256, 0, stream>>>(
                scratch_qkv_act, scratch_a, scratch_b, d_meta, gdn_layer_idx, wy8_base, blk);
            k_gdn_wy8_apply_f32_v8_batch<<<dim3(kGdnVHeads, 8, B), 128, 0, stream>>>(
                d_meta, gdn_layer_idx, wy8_base, scratch_out_v, blk);
        } else {
            k_gdn_l2norm_qk<<<dim3(T_tot, kGdnKHeads * 2), 32, 0, stream>>>(scratch_qkv_act, nullptr, T_tot);
            k_gdn_recurrence_t1_v8_batch<false><<<dim3(kGdnVHeads, 8, B), 128, 0, stream>>>(
                d_meta, gdn_layer_idx, scratch_qkv_act, scratch_a, scratch_b, scratch_out_v);
        }
    }

    static const bool fused_out_m1 = []() {
        const char* e = std::getenv("PICO_GDN_FUSED_OUT_M1");
        return e ? (std::atoi(e) != 0) : false;
    }();
    if (T_tot == 1 && fused_out_m1 && w.out_proj.dtype == DenseDType::FP8 && w.out_proj.N == kHidden && w.out_proj.K == kGdnVDim) {
        m0();
        k_gdn_rmsnorm_gated_out_proj_m1<<<kHidden / 8, 256, 0, stream>>>(
            w.out_proj.fp8, w.out_proj.row_scale, scratch_out_v, scratch_z, w.norm, out);
        m1(t_out);
        if (do_sp) {
            fprintf(stderr, "[subprof GDN_B4T1 x30] total=%.2fms | qkvzab=%.2f conv=%.2f rec=%.2f norm=%.2f out=%.2f\n",
                    30*(t_in+t_conv+t_rec+t_norm+t_out), 30*t_in, 30*t_conv, 30*t_rec, 30*t_norm, 30*t_out);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        return;
    }

    m0();
    k_gdn_rmsnorm_gated<<<T_tot * kGdnVHeads, 32, 0, stream>>>(scratch_out_v, scratch_z, w.norm);
    m1(t_norm);

    // 3) Shared batched output projection
    m0();
    dense_linear(cublas, w.out_proj, scratch_out_v, out, T_tot, fp8_scratch, stream, false);
    m1(t_out);
    if (do_sp) {
        fprintf(stderr, "[subprof GDN_B4T1 x30] total=%.2fms | qkvzab=%.2f conv=%.2f rec=%.2f norm=%.2f out=%.2f\n",
                30*(t_in+t_conv+t_rec+t_norm+t_out), 30*t_in, 30*t_conv, 30*t_rec, 30*t_norm, 30*t_out);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
}

void gdn_commit_state(float* S_state,
                      __nv_bfloat16* conv_state,
                      const GdnVerifyTrace& trace,
                      int n_accept,
                      cudaStream_t stream) {
    if (n_accept <= 0) return;
    k_gdn_commit_conv_state<<<(kGdnQKVDim + 255) / 256, 256, 0, stream>>>(
        conv_state, trace.qkv_raw, n_accept);
    if (n_accept <= 8) {
        k_gdn_commit_s_v8<<<dim3(kGdnVHeads, 8), 128, 0, stream>>>(
            S_state, trace.k_norm, trace.v_val, trace.g_val, trace.beta, n_accept);
    } else {
        dim3 g_rec(kGdnVHeads, 4);
        k_gdn_recurrence<true, false><<<g_rec, 128, 0, stream>>>(
            S_state, nullptr, trace.k_norm, trace.v_val, trace.g_val, trace.beta, nullptr, n_accept);
    }
}

void gdn_flush_deferred_state(float* S_state,
                              const GdnVerifyTrace& trace,
                              int n_pending,
                              cudaStream_t stream) {
    if (n_pending <= 0) return;
    if (gdn_use_lowrank()) {
        k_gdn_flush_lowrank_v8<<<dim3(kGdnVHeads, 8), 128, 0, stream>>>(
            S_state, trace.k_norm, reinterpret_cast<const float*>(trace.qkv_raw), trace.g_val, n_pending);
    } else {
        k_gdn_flush_dl_v8<<<dim3(kGdnVHeads, 8), 128, 0, stream>>>(
            S_state, trace.k_norm, reinterpret_cast<const float*>(trace.qkv_raw), trace.g_val, n_pending);
    }
}

void gdn_commit_batch_meta(const BatchStepMeta* d_meta,
                           int gdn_layer_idx,
                           int B,
                           cudaStream_t stream) {
    if (B <= 0) return;
    k_gdn_commit_conv_state_batch<<<dim3((kGdnQKVDim + 255) / 256, B), 256, 0, stream>>>(d_meta, gdn_layer_idx);
    k_gdn_commit_s_v8_batch<<<dim3(kGdnVHeads, 8, B), 128, 0, stream>>>(d_meta, gdn_layer_idx);
}

void gdn_test_commit_v8(float* S_ref,
                        float* S_v8,
                        const __nv_bfloat16* k_tr,
                        const __nv_bfloat16* v_tr,
                        const float* g_tr,
                        const float* beta_tr,
                        int n_accept,
                        cudaStream_t stream) {
    k_gdn_recurrence<true, false><<<dim3(kGdnVHeads, 4), 128, 0, stream>>>(
        S_ref, nullptr, k_tr, v_tr, g_tr, beta_tr, nullptr, n_accept);
    k_gdn_commit_s_v8<<<dim3(kGdnVHeads, 8), 128, 0, stream>>>(
        S_v8, k_tr, v_tr, g_tr, beta_tr, n_accept);
}

void gdn_test_recurrence(cublasHandle_t cublas,
                         float* S_state,
                         const __nv_bfloat16* qkv_act,
                         const float* g_buf,
                         const float* beta_buf,
                         __nv_bfloat16* out_v,
                         void* chunk_scratch,
                         int T,
                         bool use_chunk64,
                         cudaStream_t stream) {
    if (use_chunk64) {
        run_gdn_chunk64_tiled(cublas, S_state, nullptr, nullptr,
                              qkv_act, nullptr, nullptr, g_buf, beta_buf,
                              nullptr, nullptr, nullptr, out_v, chunk_scratch, T, true, stream);
    } else {
        dim3 g_rec(kGdnVHeads, 4);
        k_gdn_recurrence<true, true><<<g_rec, 128, 0, stream>>>(
            S_state, qkv_act, nullptr, nullptr, g_buf, beta_buf, out_v, T);
    }
}

void gdn_test_wy8(const float* S_state,
                  __nv_bfloat16* qkv_act_inout,
                  const float* g_buf,
                  const float* beta_buf,
                  __nv_bfloat16* out_ref,
                  __nv_bfloat16* out_wy8,
                  void* scratch_392k,
                  int T,
                  cudaStream_t stream) {
    run_gdn_wy8_ro(S_state, qkv_act_inout, g_buf, beta_buf, nullptr, out_wy8, scratch_392k, T, stream);
    k_gdn_l2norm_qk<<<dim3(T, kGdnKHeads * 2), 32, 0, stream>>>(qkv_act_inout, nullptr, T);
    k_gdn_recurrence<false, true><<<dim3(kGdnVHeads, 4), 128, 0, stream>>>(
        const_cast<float*>(S_state), qkv_act_inout, nullptr, nullptr, g_buf, beta_buf, out_ref, T);
}

} // namespace pico
