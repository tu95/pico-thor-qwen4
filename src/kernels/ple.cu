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
    dense_linear(cublas, ple.key_proj,   ple_emb, scratch_key, T, fp8_scratch, stream, false);
    dense_linear(cublas, ple.value_proj, ple_emb, scratch_val, T, fp8_scratch, stream, false);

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
    dense_linear(cublas, ple.key_proj,   ple_emb, scratch_key, T_tot, fp8_scratch, stream, false);
    dense_linear(cublas, ple.value_proj, ple_emb, scratch_val, T_tot, fp8_scratch, stream, false);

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

void ple_commit_state(__nv_bfloat16* conv_state,
                      const __nv_bfloat16* gated_normed_buf,
                      int n_accept,
                      cudaStream_t stream) {
    if (n_accept <= 0) return;
    k_ple_commit_state<<<(kHCDim + 255) / 256, 256, 0, stream>>>(conv_state, gated_normed_buf, n_accept);
}

} // namespace pico
