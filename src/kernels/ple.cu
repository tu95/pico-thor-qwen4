#include "ple.cuh"
#include "dense.cuh"

namespace pico {
namespace {

// Fused PLE norm_key + norm_query + dot/sqrt(2048) + sign*sqrt(max(|g|,1e-6)) + sigmoid(g)*V + norm_conv!
// Grid = (T * 4), Block = 256 (each thread owns 8 dims of H=2048).
__global__ void k_ple_gate_and_norm(const __nv_bfloat16* __restrict__ K_raw,     // [T, 4, 2048]
                                    const __nv_bfloat16* __restrict__ V,         // [T, 2048]
                                    const __nv_bfloat16* __restrict__ hyper,     // [T, 4, 2048]
                                    const __nv_bfloat16* __restrict__ w_k,       // [4, 2048] (1+w)
                                    const __nv_bfloat16* __restrict__ w_q,       // [4, 2048] (1+w)
                                    const __nv_bfloat16* __restrict__ w_c,       // [4, 2048] (1+w)
                                    __nv_bfloat16* __restrict__ gated_out,       // [T, 4, 2048]
                                    __nv_bfloat16* __restrict__ gated_norm_out)  // [T, 4, 2048]
{
    const int row = blockIdx.x; // t * 4 + s
    const int t   = row >> 2;
    const int s   = row & 3;

    const __nv_bfloat16* rk = K_raw + (size_t)row * kHidden;
    const __nv_bfloat16* rq = hyper + (size_t)row * kHidden;
    const __nv_bfloat16* rv = V     + (size_t)t   * kHidden;
    const __nv_bfloat16* wk = w_k   + (size_t)s   * kHidden;
    const __nv_bfloat16* wq = w_q   + (size_t)s   * kHidden;
    const __nv_bfloat16* wc = w_c   + (size_t)s   * kHidden;

    float kv[8], qv[8];
    float ssk = 0.0f, ssq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = threadIdx.x + i * 256;
        kv[i] = bf16_to_f32(rk[d]);
        qv[i] = bf16_to_f32(rq[d]);
        ssk = fmaf(kv[i], kv[i], ssk);
        ssq = fmaf(qv[i], qv[i], ssq);
    }

    __shared__ float sm_k[8], sm_q[8], sm_dot[8], sm_gv[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    ssk = warp_reduce_sum(ssk);
    ssq = warp_reduce_sum(ssq);
    if (lane == 0) { sm_k[wid] = ssk; sm_q[wid] = ssq; }
    __syncthreads();
    if (wid == 0) {
        float vk = (lane < 8) ? sm_k[lane] : 0.0f;
        float vq = (lane < 8) ? sm_q[lane] : 0.0f;
        vk = warp_reduce_sum(vk);
        vq = warp_reduce_sum(vq);
        if (lane == 0) {
            sm_k[0] = rsqrtf(vk / (float)kHidden + kRmsEps);
            sm_q[0] = rsqrtf(vq / (float)kHidden + kRmsEps);
        }
    }
    __syncthreads();
    const float inv_k = sm_k[0];
    const float inv_q = sm_q[0];

    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = threadIdx.x + i * 256;
        float kn = kv[i] * inv_k * (1.0f + bf16_to_f32(__ldg(wk + d)));
        float qn = qv[i] * inv_q * (1.0f + bf16_to_f32(__ldg(wq + d)));
        dot = fmaf(kn, qn, dot);
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) sm_dot[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float vd = (lane < 8) ? sm_dot[lane] : 0.0f;
        vd = warp_reduce_sum(vd);
        if (lane == 0) {
            float g = vd * (1.0f / 45.254833995939045f); // 1 / sqrt(2048)
            float sg = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sg;
            sm_dot[0] = sigmoid_f32(g);
        }
    }
    __syncthreads();
    const float gate_sig = sm_dot[0];

    float gv[8];
    float ssg = 0.0f;
    __nv_bfloat16* rg = gated_out + (size_t)row * kHidden;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = threadIdx.x + i * 256;
        float v = gate_sig * bf16_to_f32(rv[d]);
        gv[i] = v;
        rg[d] = f32_to_bf16(v);
        ssg = fmaf(v, v, ssg);
    }
    ssg = warp_reduce_sum(ssg);
    if (lane == 0) sm_gv[wid] = ssg;
    __syncthreads();
    if (wid == 0) {
        float vg = (lane < 8) ? sm_gv[lane] : 0.0f;
        vg = warp_reduce_sum(vg);
        if (lane == 0) sm_gv[0] = rsqrtf(vg / (float)kHidden + kRmsEps);
    }
    __syncthreads();
    const float inv_g = sm_gv[0];

    __nv_bfloat16* rgn = gated_norm_out + (size_t)row * kHidden;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = threadIdx.x + i * 256;
        float gn = gv[i] * inv_g * (1.0f + bf16_to_f32(__ldg(wc + d)));
        rgn[d] = f32_to_bf16(gn);
    }
}

// Causal dilated-3 depthwise conv1d (k=4 -> taps at t-9, t-6, t-3, t) + SiLU + hyper += gated + conv_out
__global__ void k_ple_dilated_conv_add(const __nv_bfloat16* __restrict__ gated,        // [T, 8192]
                                       const __nv_bfloat16* __restrict__ gated_normed, // [T, 8192]
                                       const __nv_bfloat16* __restrict__ conv_w,       // [8192, 4]
                                       const __nv_bfloat16* __restrict__ conv_state,   // [9, 8192]
                                       __nv_bfloat16* __restrict__ hyper,              // [T, 8192]
                                       int T) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= kHCDim) return;

    const float w0 = bf16_to_f32(__ldg(conv_w + (size_t)ch * 4 + 0));
    const float w1 = bf16_to_f32(__ldg(conv_w + (size_t)ch * 4 + 1));
    const float w2 = bf16_to_f32(__ldg(conv_w + (size_t)ch * 4 + 2));
    const float w3 = bf16_to_f32(__ldg(conv_w + (size_t)ch * 4 + 3));

    auto get_in = [&](int idx) -> float {
        // idx < 0 -> from conv_state[9 + idx] (idx in -9..-1 -> state 0..8)
        if (idx < 0) return bf16_to_f32(conv_state[(size_t)(kPleStateLen + idx) * kHCDim + ch]);
        return bf16_to_f32(gated_normed[(size_t)idx * kHCDim + ch]);
    };

    for (int t = 0; t < T; ++t) {
        float acc = w0 * get_in(t - 9)
                  + w1 * get_in(t - 6)
                  + w2 * get_in(t - 3)
                  + w3 * get_in(t);
        float c_out = silu_f32(acc);
        size_t off = (size_t)t * kHCDim + ch;
        float h = bf16_to_f32(hyper[off]) + bf16_to_f32(gated[off]) + c_out;
        hyper[off] = f32_to_bf16(h);
    }
}

__global__ void k_ple_commit_state(__nv_bfloat16* __restrict__ conv_state,        // [9, 8192]
                                   const __nv_bfloat16* __restrict__ new_normed,  // [>= n_accept, 8192]
                                   int n_accept) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= kHCDim) return;

    // Shift existing state left by n_accept and append tail of new_normed
    __nv_bfloat16 tmp[kPleStateLen];
    if (n_accept >= kPleStateLen) {
        int base = n_accept - kPleStateLen;
#pragma unroll
        for (int i = 0; i < kPleStateLen; ++i) {
            tmp[i] = new_normed[(size_t)(base + i) * kHCDim + ch];
        }
    } else {
        int keep = kPleStateLen - n_accept;
        for (int i = 0; i < keep; ++i) {
            tmp[i] = conv_state[(size_t)(i + n_accept) * kHCDim + ch];
        }
        for (int i = 0; i < n_accept; ++i) {
            tmp[keep + i] = new_normed[(size_t)i * kHCDim + ch];
        }
    }
#pragma unroll
    for (int i = 0; i < kPleStateLen; ++i) {
        conv_state[(size_t)i * kHCDim + ch] = tmp[i];
    }
}

// 2D-grid batched PLE dilated-3 conv + add (Grid = (kHCDim/256, B), static CUDA Graph safe!)
__global__ void k_ple_dilated_conv_add_batch(const __nv_bfloat16* __restrict__ gated,        // [B * blk, 8192]
                                             const __nv_bfloat16* __restrict__ gated_normed, // [B * blk, 8192]
                                             const __nv_bfloat16* __restrict__ conv_w,       // [8192, 4]
                                             const BatchStepMeta* __restrict__ meta,
                                             __nv_bfloat16* __restrict__ hyper,              // [B * blk, 8192]
                                             int blk) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= kHCDim) return;
    const int b = blockIdx.y;
    const size_t base_off = (size_t)b * blk * kHCDim;
    const __nv_bfloat16* conv_state = meta->ple_conv[b];
    const __nv_bfloat16* g_b  = gated        + base_off;
    const __nv_bfloat16* gn_b = gated_normed + base_off;
    __nv_bfloat16*       hy_b = hyper        + base_off;

    const float w0 = bf16_to_f32(__ldg(conv_w + (size_t)ch * 4 + 0));
    const float w1 = bf16_to_f32(__ldg(conv_w + (size_t)ch * 4 + 1));
    const float w2 = bf16_to_f32(__ldg(conv_w + (size_t)ch * 4 + 2));
    const float w3 = bf16_to_f32(__ldg(conv_w + (size_t)ch * 4 + 3));

    auto get_in = [&](int idx) -> float {
        if (idx < 0) return bf16_to_f32(conv_state[(size_t)(kPleStateLen + idx) * kHCDim + ch]);
        return bf16_to_f32(gn_b[(size_t)idx * kHCDim + ch]);
    };

    for (int t = 0; t < blk; ++t) {
        float acc = w0 * get_in(t - 9) + w1 * get_in(t - 6) + w2 * get_in(t - 3) + w3 * get_in(t);
        float c_out = silu_f32(acc);
        size_t off = (size_t)t * kHCDim + ch;
        hy_b[off] = f32_to_bf16(bf16_to_f32(hy_b[off]) + bf16_to_f32(g_b[off]) + c_out);
    }
}

// 2D-grid batched PLE conv_state commit (Grid = (kHCDim/256, B), static CUDA Graph safe!)
// If fixed_n > 0: commits fixed_n tokens (update_state==true); else reads meta->n_commit[b]!
__global__ void k_ple_commit_state_batch(const BatchStepMeta* __restrict__ meta,
                                         const __nv_bfloat16* __restrict__ gated_normed_base, // [B * stride_blk, 8192]
                                         int stride_blk,
                                         int fixed_n) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= kHCDim) return;
    const int b = blockIdx.y;
    const int n_accept = (fixed_n > 0) ? fixed_n : meta->n_commit[b];
    if (n_accept <= 0) return;

    __nv_bfloat16* conv_state = meta->ple_conv[b];
    const __nv_bfloat16* new_normed = gated_normed_base + (size_t)b * stride_blk * kHCDim;

    __nv_bfloat16 tmp[kPleStateLen];
    if (n_accept >= kPleStateLen) {
        int base = n_accept - kPleStateLen;
#pragma unroll
        for (int i = 0; i < kPleStateLen; ++i) tmp[i] = new_normed[(size_t)(base + i) * kHCDim + ch];
    } else {
        int keep = kPleStateLen - n_accept;
        for (int i = 0; i < keep; ++i) tmp[i] = conv_state[(size_t)(i + n_accept) * kHCDim + ch];
        for (int i = 0; i < n_accept; ++i) tmp[keep + i] = new_normed[(size_t)i * kHCDim + ch];
    }
#pragma unroll
    for (int i = 0; i < kPleStateLen; ++i) conv_state[(size_t)i * kHCDim + ch] = tmp[i];
}

// Fused T == 1 (blk == 1) PLE gate + RMSNorm + dilated-3 conv1d + hyper add + optional conv_state shift!
// Grid = (4, B), Block = 256: eliminates 2 launches + scratch_gated + gated_normed global round-trips!
template <bool UPDATE_STATE, bool USE_META>
__global__ void k_ple_gate_conv_commit_t1(const __nv_bfloat16* K_raw,          // [B, 4, 2048]
                                          const __nv_bfloat16* V,              // [B, 2048]
                                          __nv_bfloat16* hyper,                // [B, 4, 2048]
                                          const __nv_bfloat16* __restrict__ w_k,
                                          const __nv_bfloat16* __restrict__ w_q,
                                          const __nv_bfloat16* __restrict__ w_c,
                                          const __nv_bfloat16* __restrict__ conv_w, // [8192, 4]
                                          __nv_bfloat16* conv_state_direct,    // [9, 8192] if !USE_META
                                          const BatchStepMeta* meta,           // if USE_META
                                          __nv_bfloat16* gated_norm_out) {     // [B, 4, 2048] if !UPDATE_STATE
    const int s   = blockIdx.x; // 0..3
    const int b   = blockIdx.y; // 0..B-1
    const int row = b * kHC + s;
    pdl_wait();

    __nv_bfloat16* conv_state = USE_META ? meta->ple_conv[b] : conv_state_direct;
    const __nv_bfloat16* rk = K_raw + (size_t)row * kHidden;
    __nv_bfloat16*       rq = hyper + (size_t)row * kHidden;
    const __nv_bfloat16* rv = V     + (size_t)b   * kHidden;
    const __nv_bfloat16* wk = w_k   + (size_t)s   * kHidden;
    const __nv_bfloat16* wq = w_q   + (size_t)s   * kHidden;
    const __nv_bfloat16* wc = w_c   + (size_t)s   * kHidden;

    float kv[8], qv[8];
    float ssk = 0.0f, ssq = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = threadIdx.x + i * 256;
        kv[i] = bf16_to_f32(rk[d]);
        qv[i] = bf16_to_f32(rq[d]);
        ssk = fmaf(kv[i], kv[i], ssk);
        ssq = fmaf(qv[i], qv[i], ssq);
    }

    __shared__ float sm_k[8], sm_q[8], sm_dot[8], sm_gv[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    ssk = warp_reduce_sum(ssk);
    ssq = warp_reduce_sum(ssq);
    if (lane == 0) { sm_k[wid] = ssk; sm_q[wid] = ssq; }
    __syncthreads();
    if (wid == 0) {
        float vk = warp_reduce_sum((lane < 8) ? sm_k[lane] : 0.0f);
        float vq = warp_reduce_sum((lane < 8) ? sm_q[lane] : 0.0f);
        if (lane == 0) {
            sm_k[0] = rsqrtf(vk / (float)kHidden + kRmsEps);
            sm_q[0] = rsqrtf(vq / (float)kHidden + kRmsEps);
        }
    }
    __syncthreads();
    const float inv_k = sm_k[0], inv_q = sm_q[0];

    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = threadIdx.x + i * 256;
        float kn = kv[i] * inv_k * (1.0f + bf16_to_f32(__ldg(wk + d)));
        float qn = qv[i] * inv_q * (1.0f + bf16_to_f32(__ldg(wq + d)));
        dot = fmaf(kn, qn, dot);
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) sm_dot[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float vd = warp_reduce_sum((lane < 8) ? sm_dot[lane] : 0.0f);
        if (lane == 0) {
            float g = vd * (1.0f / 45.254833995939045f);
            float sg = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
            g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * sg;
            sm_dot[0] = sigmoid_f32(g);
        }
    }
    __syncthreads();
    const float gate_sig = sm_dot[0];

    float gv[8];
    float ssg = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = threadIdx.x + i * 256;
        float v = gate_sig * bf16_to_f32(rv[d]);
        gv[i] = v;
        ssg = fmaf(v, v, ssg);
    }
    ssg = warp_reduce_sum(ssg);
    if (lane == 0) sm_gv[wid] = ssg;
    __syncthreads();
    if (wid == 0) {
        float vg = warp_reduce_sum((lane < 8) ? sm_gv[lane] : 0.0f);
        if (lane == 0) sm_gv[0] = rsqrtf(vg / (float)kHidden + kRmsEps);
    }
    __syncthreads();
    const float inv_g = sm_gv[0];

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d  = threadIdx.x + i * 256;
        const int ch = s * kHidden + d;
        const __nv_bfloat16 g_bf  = f32_to_bf16(gv[i]);
        const __nv_bfloat16 gn_bf = f32_to_bf16(gv[i] * inv_g * (1.0f + bf16_to_f32(__ldg(wc + d))));
        const float w0 = bf16_to_f32(__ldg(conv_w + (size_t)ch * 4 + 0));
        const float w1 = bf16_to_f32(__ldg(conv_w + (size_t)ch * 4 + 1));
        const float w2 = bf16_to_f32(__ldg(conv_w + (size_t)ch * 4 + 2));
        const float w3 = bf16_to_f32(__ldg(conv_w + (size_t)ch * 4 + 3));
        const float c0 = bf16_to_f32(conv_state[(size_t)0 * kHCDim + ch]);
        const float c3 = bf16_to_f32(conv_state[(size_t)3 * kHCDim + ch]);
        const float c6 = bf16_to_f32(conv_state[(size_t)6 * kHCDim + ch]);
        const float acc = w0 * c0 + w1 * c3 + w2 * c6 + w3 * bf16_to_f32(gn_bf);
        rq[d] = f32_to_bf16(qv[i] + bf16_to_f32(g_bf) + silu_f32(acc));
        if constexpr (UPDATE_STATE) {
#pragma unroll
            for (int k = 0; k < kPleStateLen - 1; ++k) {
                conv_state[(size_t)k * kHCDim + ch] = conv_state[(size_t)(k + 1) * kHCDim + ch];
            }
            conv_state[(size_t)(kPleStateLen - 1) * kHCDim + ch] = gn_bf;
        } else if (gated_norm_out) {
            gated_norm_out[(size_t)row * kHidden + d] = gn_bf;
        }
    }
}

} // namespace

void ple_forward(cublasHandle_t cublas,
                 const PleLayerWeights& ple,
                 const __nv_bfloat16* ple_emb,
                 __nv_bfloat16* hyper,
                 __nv_bfloat16* conv_state,
                 __nv_bfloat16* scratch_key,
                 __nv_bfloat16* scratch_val,
                 __nv_bfloat16* scratch_gated,
                 __nv_bfloat16* gated_normed_out,
                 __nv_bfloat16* fp8_scratch,
                 int T,
                 bool update_state,
                 cudaStream_t stream) {
    if (T <= 0) return;
    if (T == 1) {
        if (!dense_linear_2way_smallm(ple.key_proj, scratch_key, ple.value_proj, scratch_val, ple_emb, 1, stream)) {
            dense_linear(cublas, ple.key_proj,   ple_emb, scratch_key, 1, fp8_scratch, stream, false);
            dense_linear(cublas, ple.value_proj, ple_emb, scratch_val, 1, fp8_scratch, stream, false);
        }
        if (update_state) {
            k_ple_gate_conv_commit_t1<true, false><<<dim3(kHC, 1), 256, 0, stream>>>(
                scratch_key, scratch_val, hyper, ple.norm_key, ple.norm_query, ple.norm_conv,
                ple.conv1d, conv_state, nullptr, nullptr);
        } else {
            k_ple_gate_conv_commit_t1<false, false><<<dim3(kHC, 1), 256, 0, stream>>>(
                scratch_key, scratch_val, hyper, ple.norm_key, ple.norm_query, ple.norm_conv,
                ple.conv1d, conv_state, nullptr, gated_normed_out);
        }
        return;
    }
    Fp8QuantAct qx{};
    if (T >= 64 && ple.key_proj.dtype == DenseDType::FP8 && ple.value_proj.dtype == DenseDType::FP8 &&
        dense_quantize_x_fp8(ple_emb, T, kPleEmbedDim, fp8_scratch, qx, stream)) {
        dense_linear_prequant_fp8(cublas, ple.key_proj,   qx, ple_emb, scratch_key, stream, false);
        dense_linear_prequant_fp8(cublas, ple.value_proj, qx, ple_emb, scratch_val, stream, false);
    } else {
        dense_linear(cublas, ple.key_proj,   ple_emb, scratch_key, T, fp8_scratch, stream, false);
        dense_linear(cublas, ple.value_proj, ple_emb, scratch_val, T, fp8_scratch, stream, false);
    }

    k_ple_gate_and_norm<<<T * kHC, 256, 0, stream>>>(
        scratch_key, scratch_val, hyper,
        ple.norm_key, ple.norm_query, ple.norm_conv,
        scratch_gated, gated_normed_out);

    k_ple_dilated_conv_add<<<(kHCDim + 255) / 256, 256, 0, stream>>>(
        scratch_gated, gated_normed_out, ple.conv1d, conv_state, hyper, T);

    if (update_state) {
        ple_commit_state(conv_state, gated_normed_out, T, stream);
    }
}

void ple_forward_batch(cublasHandle_t cublas,
                       const PleLayerWeights& ple,
                       const __nv_bfloat16* ple_emb,
                       __nv_bfloat16* hyper,
                       __nv_bfloat16* const* conv_states,
                       __nv_bfloat16* scratch_key,
                       __nv_bfloat16* scratch_val,
                       __nv_bfloat16* scratch_gated,
                       __nv_bfloat16* gated_normed_out,
                       __nv_bfloat16* fp8_scratch,
                       int B, int blk,
                       bool update_state,
                       cudaStream_t stream) {
    const int T_tot = B * blk;
    if (T_tot <= 0) return;
    if (!dense_linear_2way_smallm(ple.key_proj, scratch_key, ple.value_proj, scratch_val, ple_emb, T_tot, stream)) {
        dense_linear(cublas, ple.key_proj,   ple_emb, scratch_key, T_tot, fp8_scratch, stream, false);
        dense_linear(cublas, ple.value_proj, ple_emb, scratch_val, T_tot, fp8_scratch, stream, false);
    }

    k_ple_gate_and_norm<<<T_tot * kHC, 256, 0, stream>>>(
        scratch_key, scratch_val, hyper,
        ple.norm_key, ple.norm_query, ple.norm_conv,
        scratch_gated, gated_normed_out);

    for (int b = 0; b < B; ++b) {
        const size_t off = (size_t)b * blk * kHCDim;
        k_ple_dilated_conv_add<<<(kHCDim + 255) / 256, 256, 0, stream>>>(
            scratch_gated + off, gated_normed_out + off, ple.conv1d, conv_states[b], hyper + off, blk);
        if (update_state) {
            ple_commit_state(conv_states[b], gated_normed_out + off, blk, stream);
        }
    }
}

void ple_forward_batch_meta(cublasHandle_t cublas,
                            const PleLayerWeights& ple,
                            const __nv_bfloat16* ple_emb,
                            __nv_bfloat16* hyper,
                            const BatchStepMeta* d_meta,
                            __nv_bfloat16* scratch_key,
                            __nv_bfloat16* scratch_val,
                            __nv_bfloat16* scratch_gated,
                            __nv_bfloat16* gated_normed_out,
                            __nv_bfloat16* fp8_scratch,
                            int B, int blk,
                            bool update_state,
                            cudaStream_t stream) {
    const int T_tot = B * blk;
    if (T_tot <= 0) return;
    static const bool ple_pdl_reg = []() {
        pdl_register(k_ple_gate_conv_commit_t1<true, true>);
        pdl_register(k_ple_gate_conv_commit_t1<false, true>);
        return true;
    }();
    (void)ple_pdl_reg;
    if (!dense_linear_2way_smallm(ple.key_proj, scratch_key, ple.value_proj, scratch_val, ple_emb, T_tot, stream)) {
        dense_linear(cublas, ple.key_proj,   ple_emb, scratch_key, T_tot, fp8_scratch, stream, false);
        dense_linear(cublas, ple.value_proj, ple_emb, scratch_val, T_tot, fp8_scratch, stream, false);
    }

    if (blk == 1) {
        if (update_state) {
            k_ple_gate_conv_commit_t1<true, true><<<dim3(kHC, B), 256, 0, stream>>>(
                scratch_key, scratch_val, hyper, ple.norm_key, ple.norm_query, ple.norm_conv,
                ple.conv1d, nullptr, d_meta, nullptr);
        } else {
            k_ple_gate_conv_commit_t1<false, true><<<dim3(kHC, B), 256, 0, stream>>>(
                scratch_key, scratch_val, hyper, ple.norm_key, ple.norm_query, ple.norm_conv,
                ple.conv1d, nullptr, d_meta, gated_normed_out);
        }
        return;
    }

    k_ple_gate_and_norm<<<T_tot * kHC, 256, 0, stream>>>(
        scratch_key, scratch_val, hyper,
        ple.norm_key, ple.norm_query, ple.norm_conv,
        scratch_gated, gated_normed_out);

    k_ple_dilated_conv_add_batch<<<dim3((kHCDim + 255) / 256, B), 256, 0, stream>>>(
        scratch_gated, gated_normed_out, ple.conv1d, d_meta, hyper, blk);

    if (update_state) {
        k_ple_commit_state_batch<<<dim3((kHCDim + 255) / 256, B), 256, 0, stream>>>(
            d_meta, gated_normed_out, blk, blk);
    }
}

void ple_commit_state(__nv_bfloat16* conv_state,
                      const __nv_bfloat16* gated_normed_buf,
                      int n_accept,
                      cudaStream_t stream) {
    if (n_accept <= 0) return;
    k_ple_commit_state<<<(kHCDim + 255) / 256, 256, 0, stream>>>(conv_state, gated_normed_buf, n_accept);
}

void ple_commit_batch_meta(const BatchStepMeta* d_meta,
                           const __nv_bfloat16* gated_normed_base,
                           int B, int verify_blk,
                           cudaStream_t stream) {
    if (B <= 0) return;
    k_ple_commit_state_batch<<<dim3((kHCDim + 255) / 256, B), 256, 0, stream>>>(
        d_meta, gated_normed_base, verify_blk, 0);
}

} // namespace pico
