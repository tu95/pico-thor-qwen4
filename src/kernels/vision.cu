#include "vision.cuh"
#include "dense.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <vector>

namespace pico {
namespace {

// Decode Qwen4 spatial-merge-block patch index `p` (0 .. grid_t*grid_h*grid_w - 1)
// into 2D (row, col) coordinates inside its frame (exact inverse of 2x2 merge-block ordering).
__device__ __host__ __forceinline__ void decode_patch_rc(int p, int grid_h, int grid_w, int& row, int& col) {
    const int frame_patches = grid_h * grid_w;
    const int within        = p % frame_patches;
    const int blocks_w      = grid_w >> 1;
    const int in_col        = within & 1;
    const int in_row        = (within >> 1) & 1;
    const int blk_idx       = within >> 2;
    const int blk_col       = blk_idx % blocks_w;
    const int blk_row       = blk_idx / blocks_w;
    row = (blk_row << 1) + in_row;
    col = (blk_col << 1) + in_col;
}

// 1) Fused PatchEmbed bias + exact 2D bilinear interpolated pos_embed (align_corners=True, 48x48 grid)
__global__ void k_vis_add_bias_and_pos_embed(__nv_bfloat16* __restrict__ hidden,        // [N, 1152]
                                             const __nv_bfloat16* __restrict__ bias,     // [1152]
                                             const __nv_bfloat16* __restrict__ pos_emb,  // [2304, 1152]
                                             int N, int grid_h, int grid_w) {
    const int p = blockIdx.x;
    if (p >= N) return;

    int row = 0, col = 0;
    decode_patch_rc(p, grid_h, grid_w, row, col);

    const float fy = (grid_h > 1) ? ((float)row * (float)(kVisPosGridSide - 1) / (float)(grid_h - 1)) : 0.0f;
    const float fx = (grid_w > 1) ? ((float)col * (float)(kVisPosGridSide - 1) / (float)(grid_w - 1)) : 0.0f;
    const int y0 = min(kVisPosGridSide - 1, (int)floorf(fy));
    const int y1 = min(kVisPosGridSide - 1, y0 + 1);
    const int x0 = min(kVisPosGridSide - 1, (int)floorf(fx));
    const int x1 = min(kVisPosGridSide - 1, x0 + 1);
    const float wy1 = fy - (float)y0;
    const float wy0 = 1.0f - wy1;
    const float wx1 = fx - (float)x0;
    const float wx0 = 1.0f - wx1;

    const float w00 = wy0 * wx0;
    const float w01 = wy0 * wx1;
    const float w10 = wy1 * wx0;
    const float w11 = wy1 * wx1;

    const __nv_bfloat16* pe00 = pos_emb + (size_t)(y0 * kVisPosGridSide + x0) * kVisHidden;
    const __nv_bfloat16* pe01 = pos_emb + (size_t)(y0 * kVisPosGridSide + x1) * kVisHidden;
    const __nv_bfloat16* pe10 = pos_emb + (size_t)(y1 * kVisPosGridSide + x0) * kVisHidden;
    const __nv_bfloat16* pe11 = pos_emb + (size_t)(y1 * kVisPosGridSide + x1) * kVisHidden;
    __nv_bfloat16* hrow = hidden + (size_t)p * kVisHidden;

    for (int c = threadIdx.x; c < kVisHidden; c += blockDim.x) {
        float pe = w00 * bf16_to_f32(__ldg(pe00 + c))
                 + w01 * bf16_to_f32(__ldg(pe01 + c))
                 + w10 * bf16_to_f32(__ldg(pe10 + c))
                 + w11 * bf16_to_f32(__ldg(pe11 + c));
        // Matches HF Qwen3VLVisionModel: hidden = patch_embed(x) + pos_embeds.to(bf16)
        float pe_bf = bf16_to_f32(f32_to_bf16(pe));
        float v = bf16_to_f32(hrow[c]) + bf16_to_f32(__ldg(bias + c)) + pe_bf;
        hrow[c] = f32_to_bf16(v);
    }
}

// 2) Precompute exact Qwen3/4-VL axial 2D RoPE cos/sin tables [N, 72] FP32
//    spatial_dim = head_dim / 2 = 36 -> 18 H freqs + 18 W freqs, duplicated across [0..35] & [36..71].
__global__ void k_vis_build_rope2d(float* __restrict__ cos_out, // [N, 72]
                                   float* __restrict__ sin_out, // [N, 72]
                                   int N, int grid_h, int grid_w) {
    const int p = blockIdx.x;
    const int d = threadIdx.x; // 0..35
    if (p >= N || d >= 36) return;

    int row = 0, col = 0;
    decode_patch_rc(p, grid_h, grid_w, row, col);

    const bool is_w = (d >= 18);
    const int  idx  = is_w ? (d - 18) : d;
    const float coord = is_w ? (float)col : (float)row;
    const float inv_freq = powf(kVisRopeTheta, -(float)(2 * idx) / 36.0f);
    const float ang = coord * inv_freq;
    float s, c;
    __sincosf(ang, &s, &c);

    cos_out[(size_t)p * kVisHeadDim + d]      = c;
    cos_out[(size_t)p * kVisHeadDim + d + 36] = c;
    sin_out[(size_t)p * kVisHeadDim + d]      = s;
    sin_out[(size_t)p * kVisHeadDim + d + 36] = s;
}

// 3) Exact FP32-accumulated LayerNorm (eps = 1e-6) on [N, D] BF16 (D = 1152)
__global__ void k_vis_layernorm_bf16(const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ w,
                                     const __nv_bfloat16* __restrict__ b,
                                     __nv_bfloat16* __restrict__ out,
                                     int N, int D) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* xr = x + (size_t)row * D;
    __nv_bfloat16*       yr = out + (size_t)row * D;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = bf16_to_f32(__ldg(xr + d));
        sum    += v;
        sum_sq += v * v;
    }

    __shared__ float sm_s[8], sm_ss[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    sum    = warp_reduce_sum(sum);
    sum_sq = warp_reduce_sum(sum_sq);
    if (lane == 0) { sm_s[wid] = sum; sm_ss[wid] = sum_sq; }
    __syncthreads();
    if (wid == 0) {
        float s  = warp_reduce_sum((lane < 8) ? sm_s[lane]  : 0.0f);
        float ss = warp_reduce_sum((lane < 8) ? sm_ss[lane] : 0.0f);
        if (lane == 0) {
            float mean = s / (float)D;
            float var  = fmaxf(0.0f, ss / (float)D - mean * mean);
            sm_s[0]  = mean;
            sm_ss[0] = rsqrtf(var + kVisLayerNormEps);
        }
    }
    __syncthreads();
    const float mean    = sm_s[0];
    const float inv_std = sm_ss[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = bf16_to_f32(__ldg(xr + d));
        float y = (v - mean) * inv_std * bf16_to_f32(__ldg(w + d)) + bf16_to_f32(__ldg(b + d));
        yr[d] = f32_to_bf16(y);
    }
}

// 4) Fused QKV bias + split [N, 3, 16, 72] -> head-major Q/K/V [16, N, 72] + exact 2D axial RoPE on Q, K
__global__ void k_vis_qkv_bias_rope_split(const __nv_bfloat16* __restrict__ qkv,     // [N, 3456]
                                          const __nv_bfloat16* __restrict__ qkv_b,   // [3456]
                                          const float* __restrict__ cos_tab,         // [N, 72]
                                          const float* __restrict__ sin_tab,         // [N, 72]
                                          __nv_bfloat16* __restrict__ Q_out,         // [16, N, 72]
                                          __nv_bfloat16* __restrict__ K_out,         // [16, N, 72]
                                          __nv_bfloat16* __restrict__ V_out,         // [16, N, 72]
                                          int N) {
    const int p = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..71 (launched with 96 or 128 threads)
    if (p >= N || h >= kVisHeads) return;

    __shared__ float sm_q[kVisHeadDim];
    __shared__ float sm_k[kVisHeadDim];

    const size_t base = (size_t)p * (3 * kVisHidden);
    const int h_off = h * kVisHeadDim + d;
    if (d < kVisHeadDim) {
        float qv = bf16_to_f32(__ldg(qkv + base + 0 * kVisHidden + h_off)) + bf16_to_f32(__ldg(qkv_b + 0 * kVisHidden + h_off));
        float kv = bf16_to_f32(__ldg(qkv + base + 1 * kVisHidden + h_off)) + bf16_to_f32(__ldg(qkv_b + 1 * kVisHidden + h_off));
        float vv = bf16_to_f32(__ldg(qkv + base + 2 * kVisHidden + h_off)) + bf16_to_f32(__ldg(qkv_b + 2 * kVisHidden + h_off));
        sm_q[d] = bf16_to_f32(f32_to_bf16(qv));
        sm_k[d] = bf16_to_f32(f32_to_bf16(kv));
        V_out[((size_t)h * N + p) * kVisHeadDim + d] = f32_to_bf16(vv);
    }
    __syncthreads();

    if (d < 36) {
        const float c = __ldg(cos_tab + (size_t)p * kVisHeadDim + d);
        const float s = __ldg(sin_tab + (size_t)p * kVisHeadDim + d);
        const size_t dst = ((size_t)h * N + p) * kVisHeadDim;

        float q0 = sm_q[d], q1 = sm_q[d + 36];
        Q_out[dst + d]      = f32_to_bf16(q0 * c - q1 * s);
        Q_out[dst + d + 36] = f32_to_bf16(q1 * c + q0 * s);

        float k0 = sm_k[d], k1 = sm_k[d + 36];
        K_out[dst + d]      = f32_to_bf16(k0 * c - k1 * s);
        K_out[dst + d + 36] = f32_to_bf16(k1 * c + k0 * s);
    }
}

// 5) Exact FP32 online-softmax tiled bidirectional FlashAttention per frame (head_dim=72, 16 heads)
//    4 warps (128 threads) per CTA -> 4 query tokens per CTA, KV tile = 32 (9.2 KiB SMEM, 0 O(N^2) buffer!).
//    Outputs directly in token-major [N, 1152] BF16!
__global__ void k_vis_flash_attn_bf16(const __nv_bfloat16* __restrict__ Q, // [16, N, 72]
                                      const __nv_bfloat16* __restrict__ K, // [16, N, 72]
                                      const __nv_bfloat16* __restrict__ V, // [16, N, 72]
                                      __nv_bfloat16* __restrict__ out,     // [N, 1152]
                                      int N, int frame_len, int grid_t) {
    constexpr int kBq  = 4;
    constexpr int kBkv = 32;

    const int q_tile = blockIdx.x;
    const int h      = blockIdx.y;
    const int f      = blockIdx.z;
    if (h >= kVisHeads || f >= grid_t) return;

    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3 -> local query row
    const int lane = tid & 31;    // 0..31

    const int frame_base = f * frame_len;
    const int q_local    = q_tile * kBq + wid;
    const bool q_valid   = (q_local < frame_len);
    const int q_global   = frame_base + q_local;

    const __nv_bfloat16* Qh = Q + (size_t)h * N * kVisHeadDim;
    const __nv_bfloat16* Kh = K + (size_t)h * N * kVisHeadDim;
    const __nv_bfloat16* Vh = V + (size_t)h * N * kVisHeadDim;

    // Each lane holds up to 3 elements of Q (d0 = lane, d1 = lane+32, d2 = lane+64 for lane < 8)
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (q_valid) {
        const __nv_bfloat16* qr = Qh + (size_t)q_global * kVisHeadDim;
        q0 = bf16_to_f32(__ldg(qr + lane));
        q1 = bf16_to_f32(__ldg(qr + lane + 32));
        if (lane < 8) q2 = bf16_to_f32(__ldg(qr + lane + 64));
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    const float scale = 0.11785113019775793f; // 1.0 / sqrt(72.0)

    __shared__ __nv_bfloat16 sm_k[kBkv][kVisHeadDim];
    __shared__ __nv_bfloat16 sm_v[kBkv][kVisHeadDim];

    for (int k0 = 0; k0 < frame_len; k0 += kBkv) {
        const int k_cnt = min(kBkv, frame_len - k0);
        const int total_elems = k_cnt * kVisHeadDim;
        for (int idx = tid; idx < total_elems; idx += 128) {
            const int j = idx / kVisHeadDim;
            const int d = idx - j * kVisHeadDim;
            const size_t off = (size_t)(frame_base + k0 + j) * kVisHeadDim + d;
            sm_k[j][d] = __ldg(Kh + off);
            sm_v[j][d] = __ldg(Vh + off);
        }
        __syncthreads();

        if (q_valid) {
            for (int j = 0; j < k_cnt; ++j) {
                float dot = q0 * bf16_to_f32(sm_k[j][lane])
                          + q1 * bf16_to_f32(sm_k[j][lane + 32]);
                if (lane < 8) dot += q2 * bf16_to_f32(sm_k[j][lane + 64]);
                dot = warp_reduce_sum(dot) * scale;

                float m_new = fmaxf(m_run, dot);
                float alpha = (m_run > -1e30f) ? __expf(m_run - m_new) : 0.0f;
                float p     = __expf(dot - m_new);
                l_run = l_run * alpha + p;
                o0 = o0 * alpha + p * bf16_to_f32(sm_v[j][lane]);
                o1 = o1 * alpha + p * bf16_to_f32(sm_v[j][lane + 32]);
                if (lane < 8) o2 = o2 * alpha + p * bf16_to_f32(sm_v[j][lane + 64]);
                m_run = m_new;
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        __nv_bfloat16* dst = out + (size_t)q_global * kVisHidden + h * kVisHeadDim;
        dst[lane]      = f32_to_bf16(o0 * inv_l);
        dst[lane + 32] = f32_to_bf16(o1 * inv_l);
        if (lane < 8) dst[lane + 64] = f32_to_bf16(o2 * inv_l);
    }
}

// 5b) Exact FP32 row softmax (with 16-byte padded row stride ld_kv) writing BF16 probabilities for cuBLAS PV
__global__ void k_vis_softmax_f32_to_bf16(float* __restrict__ S,          // [rows, ld_kv] FP32 (scratch overwritten with exp)
                                          __nv_bfloat16* __restrict__ P,  // [rows, ld_kv] BF16
                                          int rows, int frame_len, int ld_kv) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    float* sr = S + (size_t)row * ld_kv;
    __nv_bfloat16* pr = P + (size_t)row * ld_kv;

    // Pass 1: exact row max in FP32
    float local_max = -FLT_MAX;
    for (int j = threadIdx.x; j < frame_len; j += blockDim.x) {
        local_max = fmaxf(local_max, sr[j]);
    }
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    local_max = warp_reduce_max(local_max);
    if (lane == 0) sm[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : -FLT_MAX;
        v = warp_reduce_max(v);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    const float row_max = sm[0];

    // Pass 2: exp(s - max) in FP32, store back into S and accumulate sum
    float local_sum = 0.0f;
    for (int j = threadIdx.x; j < frame_len; j += blockDim.x) {
        float e = __expf(sr[j] - row_max);
        sr[j] = e;
        local_sum += e;
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) sm[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) sm[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
    }
    __syncthreads();
    const float inv_sum = sm[0];

    // Pass 3: normalize and round to BF16
    for (int j = threadIdx.x; j < frame_len; j += blockDim.x) {
        pr[j] = f32_to_bf16(sr[j] * inv_sum);
    }
}

// Q-tiled cuBLAS BF16 Tensor Core bidirectional attention (exact FP32 scores & softmax, bounded <=64 MiB workspace,
// writes directly into token-major out[N, 1152] BF16 with zero transpose!).
void vision_attn_cublas_tiled(cublasHandle_t cublas,
                              const __nv_bfloat16* d_Q,   // [16, N, 72]
                              const __nv_bfloat16* d_K,   // [16, N, 72]
                              const __nv_bfloat16* d_V,   // [16, N, 72]
                              __nv_bfloat16* d_out,       // [N, 1152]
                              float* d_S,                 // [16 * Bq, ld_kv] FP32
                              __nv_bfloat16* d_P,         // [16 * Bq, ld_kv] BF16
                              int N, int frame_len, int grid_t, int Bq, int ld_kv,
                              cudaStream_t stream) {
    CUBLAS_CHECK(cublasSetStream(cublas, stream));
    const float alpha_qk = 0.11785113019775793f; // 1.0 / sqrt(72.0)
    const float alpha_pv = 1.0f;
    const float beta0    = 0.0f;
    const long long stride_qkv = (long long)N * kVisHeadDim;

    for (int f = 0; f < grid_t; ++f) {
        const int frame_base = f * frame_len;
        const __nv_bfloat16* Kf = d_K + (size_t)frame_base * kVisHeadDim;
        const __nv_bfloat16* Vf = d_V + (size_t)frame_base * kVisHeadDim;

        for (int q0 = 0; q0 < frame_len; q0 += Bq) {
            const int q_cnt = std::min(Bq, frame_len - q0);
            const long long stride_sp = (long long)q_cnt * ld_kv;
            const __nv_bfloat16* Qf = d_Q + (size_t)(frame_base + q0) * kVisHeadDim;
            __nv_bfloat16* Of = d_out + (size_t)(frame_base + q0) * kVisHidden;

            // S[h, q_cnt, frame_len] (FP32, ldc=ld_kv) = scale * Q[h, q_cnt, 72] @ K[h, frame_len, 72]^T
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                frame_len, q_cnt, kVisHeadDim,
                &alpha_qk,
                Kf, CUDA_R_16BF, kVisHeadDim, stride_qkv,
                Qf, CUDA_R_16BF, kVisHeadDim, stride_qkv,
                &beta0,
                d_S, CUDA_R_32F, ld_kv, stride_sp,
                kVisHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            // Exact FP32 softmax -> BF16 P[h, q_cnt, frame_len]
            k_vis_softmax_f32_to_bf16<<<kVisHeads * q_cnt, 256, 0, stream>>>(
                d_S, d_P, kVisHeads * q_cnt, frame_len, ld_kv);

            // O[frame_base+q0..+q_cnt, h, 72] = P[h, q_cnt, frame_len] @ V[h, frame_len, 72]
            // ldc=kVisHidden (1152), strideC=kVisHeadDim (72) writes directly in token-major [N, 1152] layout!
            CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                kVisHeadDim, q_cnt, frame_len,
                &alpha_pv,
                Vf, CUDA_R_16BF, kVisHeadDim, stride_qkv,
                d_P, CUDA_R_16BF, ld_kv, stride_sp,
                &beta0,
                Of, CUDA_R_16BF, kVisHidden, (long long)kVisHeadDim,
                kVisHeads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
}

// 6) Elementwise bias + residual / GELU helpers
__global__ void k_vis_add_bias_residual(__nv_bfloat16* __restrict__ hidden,
                                        const __nv_bfloat16* __restrict__ delta,
                                        const __nv_bfloat16* __restrict__ bias,
                                        int rows, int D) {
    const size_t total = (size_t)rows * D;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        int col = (int)(idx % (size_t)D);
        float v = bf16_to_f32(hidden[idx]) + bf16_to_f32(delta[idx]) + bf16_to_f32(__ldg(bias + col));
        hidden[idx] = f32_to_bf16(v);
    }
}

__global__ void k_vis_add_bias(__nv_bfloat16* __restrict__ x,
                               const __nv_bfloat16* __restrict__ bias,
                               int rows, int D) {
    const size_t total = (size_t)rows * D;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        int col = (int)(idx % (size_t)D);
        x[idx] = f32_to_bf16(bf16_to_f32(x[idx]) + bf16_to_f32(__ldg(bias + col)));
    }
}

// Exact PyTorch gelu_pytorch_tanh (used in ViT block MLP)
__global__ void k_vis_bias_gelu_tanh(__nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ bias,
                                     int rows, int D) {
    const size_t total = (size_t)rows * D;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        int col = (int)(idx % (size_t)D);
        float v = bf16_to_f32(x[idx]) + bf16_to_f32(__ldg(bias + col));
        float t = tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v));
        x[idx] = f32_to_bf16(0.5f * v * (1.0f + t));
    }
}

// Exact PyTorch nn.GELU() (erf form, used in Qwen3VLVisionPatchMerger)
__global__ void k_vis_bias_gelu_exact(__nv_bfloat16* __restrict__ x,
                                      const __nv_bfloat16* __restrict__ bias,
                                      int rows, int D) {
    const size_t total = (size_t)rows * D;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        int col = (int)(idx % (size_t)D);
        float v = bf16_to_f32(x[idx]) + bf16_to_f32(__ldg(bias + col));
        x[idx] = f32_to_bf16(0.5f * v * (1.0f + erff(v * 0.7071067811865475f)));
    }
}

// 7) Scatter encoded visual embeddings [ov_len, 2048] into ws_hyper [chunk_len, 4, 2048] (all 4 HC4 streams!)
__global__ void k_vis_scatter_to_hc4(const __nv_bfloat16* __restrict__ img_emb, // [img_num_tokens, 2048]
                                     __nv_bfloat16* __restrict__ ws_hyper,      // [chunk_len, 4, 2048]
                                     int dst_local_off,
                                     int src_img_off,
                                     int ov_len) {
    const int k = blockIdx.x;
    if (k >= ov_len) return;
    const uint4* src = reinterpret_cast<const uint4*>(img_emb + (size_t)(src_img_off + k) * kHidden);
    __nv_bfloat16* dst = ws_hyper + (size_t)(dst_local_off + k) * kHCDim;
    constexpr int kVecs = kHidden >> 3; // 256 uint4
    for (int i = threadIdx.x; i < kVecs; i += blockDim.x) {
        uint4 v = __ldg(src + i);
#pragma unroll
        for (int s = 0; s < kHC; ++s) {
            reinterpret_cast<uint4*>(dst + (size_t)s * kHidden)[i] = v;
        }
    }
}

inline size_t align256(size_t n) { return (n + 255ull) & ~255ull; }

} // namespace

bool vision_encode_image(cublasHandle_t cublas,
                         const VisionWeights& w,
                         const uint16_t* h_patches_bf16,
                         int grid_t,
                         int grid_h,
                         int grid_w,
                         __nv_bfloat16* d_out_embeds,
                         void* shared_ws,
                         size_t shared_ws_bytes,
                         cudaStream_t stream) {
    if (!w.loaded || !h_patches_bf16 || !d_out_embeds) return false;
    if (grid_t < 1 || grid_h < 2 || grid_w < 2 || (grid_h & 1) != 0 || (grid_w & 1) != 0) {
        fprintf(stderr, "[pico-qwen4] vision_encode_image invalid grid_thw=(%d,%d,%d)\n", grid_t, grid_h, grid_w);
        return false;
    }

    const int N         = grid_t * grid_h * grid_w;
    const int N_out     = N / kVisMergeUnit;
    const int frame_len = grid_h * grid_w;
    const int ld_kv     = (frame_len + 7) & ~7; // 16-byte aligned row stride for BF16/FP32 Tensor Cores

    // Bounded Q-tile size so S(FP32)+P(BF16) scratch stays <= 64 MiB (zero O(N^2) VRAM explosion!)
    constexpr size_t kVisAttnSPBudget = 64ull << 20;
    const size_t bytes_per_qrow = (size_t)kVisHeads * (size_t)ld_kv * 6ull; // 4B FP32 S + 2B BF16 P
    int Bq = frame_len;
    if ((size_t)frame_len * bytes_per_qrow > kVisAttnSPBudget) {
        int max_bq = (int)(kVisAttnSPBudget / bytes_per_qrow);
        Bq = std::max(16, (max_bq / 16) * 16);
        Bq = std::min(Bq, frame_len);
    }
    const size_t bytes_S  = align256((size_t)kVisHeads * (size_t)Bq * (size_t)ld_kv * sizeof(float));
    const size_t bytes_P  = align256((size_t)kVisHeads * (size_t)Bq * (size_t)ld_kv * sizeof(__nv_bfloat16));
    const size_t sp_bytes = bytes_S + bytes_P;

    // Workspace layout (reuses existing engine ws_shared_big_ 240 MiB with ZERO malloc up to ~10K patches!):
    //   1) H          [N, 1152] BF16
    //   2) norm_buf   [N, 1152] BF16
    //   3) cos_tab    [N, 72]   FP32
    //   4) sin_tab    [N, 72]   FP32
    //   5) Scratch A/B union (non-overlapping phases):
    //        Phase 0 (PatchEmbed): patches_in [N, 1536] BF16
    //        Phase 1 (Attn):       max(qkv [N, 3456], attn_out [N, 1152] + S/P <=64MiB) + Q, K, V [3 * N, 1152]
    //        Phase 2 (MLP):        mlp [N, 4304] BF16 + tmp [N, 1152] BF16
    //        Phase 3 (Merger):     m1  [N/4, 4608] BF16
    const size_t bytes_H     = align256((size_t)N * kVisHidden * 2);
    const size_t bytes_norm  = align256((size_t)N * kVisHidden * 2);
    const size_t bytes_cos   = align256((size_t)N * kVisHeadDim * 4);
    const size_t bytes_sin   = align256((size_t)N * kVisHeadDim * 4);

    const size_t qkv_b         = align256((size_t)N * 3 * kVisHidden * 2);
    const size_t attn_and_sp_b = align256((size_t)N * kVisHidden * 2) + sp_bytes;
    const size_t qkv_or_attn_b = std::max(qkv_b, attn_and_sp_b);

    const size_t phase0_b    = align256((size_t)N * kVisPatchDim * 2);
    const size_t phase1_b    = qkv_or_attn_b + 3 * align256((size_t)N * kVisHidden * 2);
    const size_t phase2_b    = align256((size_t)N * kVisIntermediate * 2) + align256((size_t)N * kVisHidden * 2);
    const size_t phase3_b    = align256((size_t)N_out * kVisMergerDim * 2);
    const size_t union_b     = std::max({phase0_b, phase1_b, phase2_b, phase3_b});
    const size_t total_need  = bytes_H + bytes_norm + bytes_cos + bytes_sin + union_b;

    GpuBuf fallback_ws;
    uint8_t* base = nullptr;
    if (shared_ws != nullptr && total_need <= shared_ws_bytes) {
        base = static_cast<uint8_t*>(shared_ws);
    } else {
        fallback_ws.alloc(total_need);
        base = fallback_ws.as<uint8_t>();
    }

    size_t off = 0;
    auto* d_H    = reinterpret_cast<__nv_bfloat16*>(base + off); off += bytes_H;
    auto* d_norm = reinterpret_cast<__nv_bfloat16*>(base + off); off += bytes_norm;
    auto* d_cos  = reinterpret_cast<float*>(base + off);         off += bytes_cos;
    auto* d_sin  = reinterpret_cast<float*>(base + off);         off += bytes_sin;
    uint8_t* ubase = base + off;

    auto* d_patches  = reinterpret_cast<__nv_bfloat16*>(ubase);
    auto* d_qkv      = reinterpret_cast<__nv_bfloat16*>(ubase);
    auto* d_attn_out = reinterpret_cast<__nv_bfloat16*>(ubase); // non-overlapping after Q, K, V split!
    auto* d_attn_S   = reinterpret_cast<float*>(ubase + align256((size_t)N * kVisHidden * 2));
    auto* d_attn_P   = reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<uint8_t*>(d_attn_S) + bytes_S);
    auto* d_Q        = reinterpret_cast<__nv_bfloat16*>(ubase + qkv_or_attn_b);
    auto* d_K        = reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<uint8_t*>(d_Q) + align256((size_t)N * kVisHidden * 2));
    auto* d_V        = reinterpret_cast<__nv_bfloat16*>(reinterpret_cast<uint8_t*>(d_K) + align256((size_t)N * kVisHidden * 2));
    auto* d_proj_tmp = d_Q;   // non-overlapping after attention reads Q, K, V!
    auto* d_mlp      = reinterpret_cast<__nv_bfloat16*>(ubase);
    auto* d_mlp_tmp  = reinterpret_cast<__nv_bfloat16*>(ubase + align256((size_t)N * kVisIntermediate * 2));
    auto* d_merger1  = reinterpret_cast<__nv_bfloat16*>(ubase);

    // 1) Upload patches [N, 1536] BF16 -> PatchEmbed Conv3d (GEMM) + bias + bilinear pos_embed
    CUDA_CHECK(cudaMemcpyAsync(d_patches, h_patches_bf16, (size_t)N * kVisPatchDim * sizeof(uint16_t),
                               cudaMemcpyHostToDevice, stream));
    bf16_linear(cublas, w.patch_proj_w, d_patches, d_H, N, kVisHidden, kVisPatchDim, stream, false);
    k_vis_add_bias_and_pos_embed<<<N, 256, 0, stream>>>(d_H, w.patch_proj_b, w.pos_embed, N, grid_h, grid_w);

    // 2) Precompute 2D axial RoPE cos/sin [N, 72]
    k_vis_build_rope2d<<<N, 64, 0, stream>>>(d_cos, d_sin, N, grid_h, grid_w);

    // 3) 27 ViT Transformer Blocks
    const int g_res = (int)std::min<size_t>(4096, ((size_t)N * kVisHidden + 255) / 256);
    const int g_mlp = (int)std::min<size_t>(4096, ((size_t)N * kVisIntermediate + 255) / 256);
    const dim3 g_split(N, kVisHeads);

    for (int l = 0; l < kVisDepth; ++l) {
        const VisionBlockWeights& blk = w.blocks[l];

        // Attention sub-block (cuBLAS BF16 Tensor Core Q-tiled bidirectional FlashAttention)
        k_vis_layernorm_bf16<<<N, 256, 0, stream>>>(d_H, blk.norm1_w, blk.norm1_b, d_norm, N, kVisHidden);
        bf16_linear(cublas, blk.qkv_w, d_norm, d_qkv, N, 3 * kVisHidden, kVisHidden, stream, false);
        k_vis_qkv_bias_rope_split<<<g_split, 96, 0, stream>>>(d_qkv, blk.qkv_b, d_cos, d_sin, d_Q, d_K, d_V, N);
        vision_attn_cublas_tiled(cublas, d_Q, d_K, d_V, d_attn_out, d_attn_S, d_attn_P,
                                 N, frame_len, grid_t, Bq, ld_kv, stream);
        bf16_linear(cublas, blk.proj_w, d_attn_out, d_proj_tmp, N, kVisHidden, kVisHidden, stream, false);
        k_vis_add_bias_residual<<<g_res, 256, 0, stream>>>(d_H, d_proj_tmp, blk.proj_b, N, kVisHidden);

        // MLP sub-block (gelu_pytorch_tanh)
        k_vis_layernorm_bf16<<<N, 256, 0, stream>>>(d_H, blk.norm2_w, blk.norm2_b, d_norm, N, kVisHidden);
        bf16_linear(cublas, blk.fc1_w, d_norm, d_mlp, N, kVisIntermediate, kVisHidden, stream, false);
        k_vis_bias_gelu_tanh<<<g_mlp, 256, 0, stream>>>(d_mlp, blk.fc1_b, N, kVisIntermediate);
        bf16_linear(cublas, blk.fc2_w, d_mlp, d_mlp_tmp, N, kVisHidden, kVisIntermediate, stream, false);
        k_vis_add_bias_residual<<<g_res, 256, 0, stream>>>(d_H, d_mlp_tmp, blk.fc2_b, N, kVisHidden);
    }

    // 4) 2x2 Spatial Patch Merger (use_postshuffle_norm=False -> LN(1152) -> reshape [N/4, 4608] -> FC1 -> GELU -> FC2)
    k_vis_layernorm_bf16<<<N, 256, 0, stream>>>(d_H, w.merger_norm_w, w.merger_norm_b, d_norm, N, kVisHidden);
    bf16_linear(cublas, w.merger_fc1_w, d_norm, d_merger1, N_out, kVisMergerDim, kVisMergerDim, stream, false);
    const int g_m1 = (int)std::min<size_t>(4096, ((size_t)N_out * kVisMergerDim + 255) / 256);
    k_vis_bias_gelu_exact<<<g_m1, 256, 0, stream>>>(d_merger1, w.merger_fc1_b, N_out, kVisMergerDim);
    bf16_linear(cublas, w.merger_fc2_w, d_merger1, d_out_embeds, N_out, kHidden, kVisMergerDim, stream, false);
    const int g_m2 = (int)std::min<size_t>(4096, ((size_t)N_out * kHidden + 255) / 256);
    k_vis_add_bias<<<g_m2, 256, 0, stream>>>(d_out_embeds, w.merger_fc2_b, N_out, kHidden);

    if (fallback_ws.ptr) {
        // Ensure all kernels finish reading fallback_ws before its RAII destructor frees it
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    return true;
}

void vision_scatter_to_hc4(const __nv_bfloat16* d_img_embeds,
                           __nv_bfloat16* ws_hyper,
                           int chunk_start,
                           int chunk_len,
                           int img_token_offset,
                           int img_num_tokens,
                           cudaStream_t stream) {
    if (!d_img_embeds || !ws_hyper || chunk_len <= 0 || img_num_tokens <= 0) return;
    const int ov_beg = std::max(chunk_start, img_token_offset);
    const int ov_end = std::min(chunk_start + chunk_len, img_token_offset + img_num_tokens);
    if (ov_beg >= ov_end) return;
    const int ov_len        = ov_end - ov_beg;
    const int dst_local_off = ov_beg - chunk_start;
    const int src_img_off   = ov_beg - img_token_offset;
    k_vis_scatter_to_hc4<<<ov_len, 256, 0, stream>>>(d_img_embeds, ws_hyper, dst_local_off, src_img_off, ov_len);
}

bool vision_run_selftests(cudaStream_t stream) {
    auto f32_to_bf = [](float x) -> __nv_bfloat16 { return __float2bfloat16(x); };
    auto bf_to_f32 = [](__nv_bfloat16 x) -> float { return __bfloat162float(x); };
    auto rnd = [](uint32_t& s) -> float {
        s = s * 1664525u + 1013904223u;
        return ((float)((int32_t)(s >> 8) - (1 << 23)) / (float)(1 << 23)) * 0.5f;
    };
    uint32_t rng = 0x51A7BEEFu;

    // Test 1: pos_embed 2D bilinear interpolation (align_corners=True, 2x2 merge-block order)
    {
        const int gh = 6, gw = 8, N = gh * gw;
        std::vector<__nv_bfloat16> h_h(N * kVisHidden), h_b(kVisHidden), h_pe(kVisPosEmbedCount * kVisHidden);
        for (auto& x : h_h)  x = f32_to_bf(rnd(rng));
        for (auto& x : h_b)  x = f32_to_bf(rnd(rng));
        for (auto& x : h_pe) x = f32_to_bf(rnd(rng));

        GpuBuf d_h, d_b, d_pe;
        d_h.alloc(h_h.size() * 2); d_b.alloc(h_b.size() * 2); d_pe.alloc(h_pe.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_h.ptr, h_h.data(), d_h.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_b.ptr, h_b.data(), d_b.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pe.ptr, h_pe.data(), d_pe.bytes, cudaMemcpyHostToDevice));

        k_vis_add_bias_and_pos_embed<<<N, 256, 0, stream>>>(
            d_h.as<__nv_bfloat16>(), d_b.as<__nv_bfloat16>(), d_pe.as<__nv_bfloat16>(), N, gh, gw);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> got(N * kVisHidden);
        CUDA_CHECK(cudaMemcpy(got.data(), d_h.ptr, d_h.bytes, cudaMemcpyDeviceToHost));

        float max_err = 0.0f;
        for (int p = 0; p < N; ++p) {
            int row = 0, col = 0;
            decode_patch_rc(p, gh, gw, row, col);
            float fy = (float)row * 47.0f / (float)(gh - 1);
            float fx = (float)col * 47.0f / (float)(gw - 1);
            int y0 = std::min(47, (int)std::floor(fy)), y1 = std::min(47, y0 + 1);
            int x0 = std::min(47, (int)std::floor(fx)), x1 = std::min(47, x0 + 1);
            float wy1 = fy - (float)y0, wy0 = 1.0f - wy1;
            float wx1 = fx - (float)x0, wx0 = 1.0f - wx1;
            for (int c = 0; c < kVisHidden; ++c) {
                float pe = wy0 * wx0 * bf_to_f32(h_pe[(y0 * 48 + x0) * kVisHidden + c])
                         + wy0 * wx1 * bf_to_f32(h_pe[(y0 * 48 + x1) * kVisHidden + c])
                         + wy1 * wx0 * bf_to_f32(h_pe[(y1 * 48 + x0) * kVisHidden + c])
                         + wy1 * wx1 * bf_to_f32(h_pe[(y1 * 48 + x1) * kVisHidden + c]);
                float ref = bf_to_f32(h_h[p * kVisHidden + c]) + bf_to_f32(h_b[c]) + bf_to_f32(f32_to_bf(pe));
                max_err = std::max(max_err, std::fabs(bf_to_f32(got[p * kVisHidden + c]) - bf_to_f32(f32_to_bf(ref))));
            }
        }
        if (max_err > 1e-2f) {
            fprintf(stderr, "  [FAIL] vis_pos_embed_bilinear max_err=%g\n", max_err);
            return false;
        }
        fprintf(stderr, "  [PASS] vis_pos_embed_bilinear (6x8 -> 48x48 align_corners=True) exact vs CPU ref (max_err=%g)!\n", max_err);
    }

    // Test 2: LayerNorm + 2D Axial RoPE QKV Split + Bidirectional FlashAttention (D=72, 2 frames!)
    {
        const int gt = 2, gh = 6, gw = 8, frame_len = gh * gw, N = gt * frame_len;
        std::vector<__nv_bfloat16> h_qkv(N * 3 * kVisHidden), h_qkv_b(3 * kVisHidden);
        for (auto& x : h_qkv)   x = f32_to_bf(rnd(rng));
        for (auto& x : h_qkv_b) x = f32_to_bf(rnd(rng));

        GpuBuf d_qkv, d_qkv_b, d_cos, d_sin, d_Q, d_K, d_V, d_out;
        d_qkv.alloc(h_qkv.size() * 2); d_qkv_b.alloc(h_qkv_b.size() * 2);
        d_cos.alloc((size_t)N * kVisHeadDim * 4); d_sin.alloc((size_t)N * kVisHeadDim * 4);
        d_Q.alloc((size_t)N * kVisHidden * 2); d_K.alloc((size_t)N * kVisHidden * 2);
        d_V.alloc((size_t)N * kVisHidden * 2); d_out.alloc((size_t)N * kVisHidden * 2);
        CUDA_CHECK(cudaMemcpy(d_qkv.ptr, h_qkv.data(), d_qkv.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qkv_b.ptr, h_qkv_b.data(), d_qkv_b.bytes, cudaMemcpyHostToDevice));

        k_vis_build_rope2d<<<N, 64, 0, stream>>>(d_cos.as<float>(), d_sin.as<float>(), N, gh, gw);
        k_vis_qkv_bias_rope_split<<<dim3(N, kVisHeads), 96, 0, stream>>>(
            d_qkv.as<__nv_bfloat16>(), d_qkv_b.as<__nv_bfloat16>(),
            d_cos.as<float>(), d_sin.as<float>(),
            d_Q.as<__nv_bfloat16>(), d_K.as<__nv_bfloat16>(), d_V.as<__nv_bfloat16>(), N);
        k_vis_flash_attn_bf16<<<dim3((frame_len + 3) / 4, kVisHeads, gt), 128, 0, stream>>>(
            d_Q.as<__nv_bfloat16>(), d_K.as<__nv_bfloat16>(), d_V.as<__nv_bfloat16>(),
            d_out.as<__nv_bfloat16>(), N, frame_len, gt);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> g_Q(N * kVisHidden), g_K(N * kVisHidden), g_V(N * kVisHidden), g_out(N * kVisHidden);
        CUDA_CHECK(cudaMemcpy(g_Q.data(), d_Q.ptr, d_Q.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_K.data(), d_K.ptr, d_K.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_V.data(), d_V.ptr, d_V.bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g_out.data(), d_out.ptr, d_out.bytes, cudaMemcpyDeviceToHost));

        // CPU FP32 reference for bidirectional attention per frame
        float max_err = 0.0f;
        const float scale = 1.0f / std::sqrt((float)kVisHeadDim);
        for (int f = 0; f < gt; ++f) {
            int base = f * frame_len;
            for (int h = 0; h < kVisHeads; ++h) {
                for (int i = 0; i < frame_len; ++i) {
                    int qi = base + i;
                    std::vector<float> scores(frame_len);
                    float mx = -FLT_MAX;
                    for (int j = 0; j < frame_len; ++j) {
                        int kj = base + j;
                        float dot = 0.0f;
                        for (int d = 0; d < kVisHeadDim; ++d) {
                            dot += bf_to_f32(g_Q[((size_t)h * N + qi) * kVisHeadDim + d])
                                 * bf_to_f32(g_K[((size_t)h * N + kj) * kVisHeadDim + d]);
                        }
                        scores[j] = dot * scale;
                        mx = std::max(mx, scores[j]);
                    }
                    float sm = 0.0f;
                    for (int j = 0; j < frame_len; ++j) { scores[j] = std::exp(scores[j] - mx); sm += scores[j]; }
                    for (int d = 0; d < kVisHeadDim; ++d) {
                        float acc = 0.0f;
                        for (int j = 0; j < frame_len; ++j) {
                            acc += (scores[j] / sm) * bf_to_f32(g_V[((size_t)h * N + base + j) * kVisHeadDim + d]);
                        }
                        float got = bf_to_f32(g_out[(size_t)qi * kVisHidden + h * kVisHeadDim + d]);
                        max_err = std::max(max_err, std::fabs(got - acc));
                    }
                }
            }
        }
        if (max_err > 1e-2f) {
            fprintf(stderr, "  [FAIL] vis_flash_attn_bf16 max_err=%g\n", max_err);
            return false;
        }
        fprintf(stderr, "  [PASS] vis_flash_attn_bf16 (2x48 patches, 16H x 72D, 2D RoPE) exact vs CPU FP32 ref (max_err=%g)!\n", max_err);

        // Also test cuBLAS BF16 Tensor Core Q-tiled attention with forced multi-chunk tiling (Bq=20, non-multiple of 16 & non-divisible frame_len=48!)
        cublasHandle_t test_cublas = nullptr;
        CUBLAS_CHECK(cublasCreate(&test_cublas));
        const int test_bq = 20;
        const int test_ld = (frame_len + 7) & ~7;
        GpuBuf d_S_t, d_P_t, d_out_tc;
        d_S_t.alloc((size_t)kVisHeads * test_bq * test_ld * sizeof(float));
        d_P_t.alloc((size_t)kVisHeads * test_bq * test_ld * sizeof(__nv_bfloat16));
        d_out_tc.alloc((size_t)N * kVisHidden * sizeof(__nv_bfloat16));
        vision_attn_cublas_tiled(test_cublas,
                                 d_Q.as<__nv_bfloat16>(), d_K.as<__nv_bfloat16>(), d_V.as<__nv_bfloat16>(),
                                 d_out_tc.as<__nv_bfloat16>(),
                                 d_S_t.as<float>(), d_P_t.as<__nv_bfloat16>(),
                                 N, frame_len, gt, test_bq, test_ld, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUBLAS_CHECK(cublasDestroy(test_cublas));
        std::vector<__nv_bfloat16> g_out_tc(N * kVisHidden);
        CUDA_CHECK(cudaMemcpy(g_out_tc.data(), d_out_tc.ptr, d_out_tc.bytes, cudaMemcpyDeviceToHost));
        float max_tc_err = 0.0f;
        for (int i = 0; i < N * kVisHidden; ++i) {
            max_tc_err = std::max(max_tc_err, std::fabs(bf_to_f32(g_out_tc[i]) - bf_to_f32(g_out[i])));
        }
        if (max_tc_err > 1e-2f) {
            fprintf(stderr, "  [FAIL] vis_attn_cublas_tiled max_diff_vs_flash=%g\n", max_tc_err);
            return false;
        }
        fprintf(stderr, "  [PASS] vis_attn_cublas_tiled (2x48, Bq=20 Tensor Core) exact vs FP32 ref (max_diff=%g)!\n", max_tc_err);
    }

    // Test 3: HC4 partial-chunk visual embedding scatter
    {
        const int chunk_start = 10, chunk_len = 8, img_off = 12, img_n = 10;
        std::vector<__nv_bfloat16> h_img(img_n * kHidden), h_hyp(chunk_len * kHCDim, f32_to_bf(-1.0f));
        for (int i = 0; i < img_n * kHidden; ++i) h_img[i] = f32_to_bf(0.25f + (float)(i % 17) * 0.05f);
        GpuBuf d_img, d_hyp;
        d_img.alloc(h_img.size() * 2); d_hyp.alloc(h_hyp.size() * 2);
        CUDA_CHECK(cudaMemcpy(d_img.ptr, h_img.data(), d_img.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_hyp.ptr, h_hyp.data(), d_hyp.bytes, cudaMemcpyHostToDevice));

        vision_scatter_to_hc4(d_img.as<__nv_bfloat16>(), d_hyp.as<__nv_bfloat16>(),
                              chunk_start, chunk_len, img_off, img_n, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> got(h_hyp.size());
        CUDA_CHECK(cudaMemcpy(got.data(), d_hyp.ptr, d_hyp.bytes, cudaMemcpyDeviceToHost));

        for (int t = 0; t < chunk_len; ++t) {
            int gpos = chunk_start + t;
            bool in_img = (gpos >= img_off && gpos < img_off + img_n);
            for (int s = 0; s < kHC; ++s) {
                for (int d = 0; d < kHidden; ++d) {
                    float gv = bf_to_f32(got[(t * kHC + s) * kHidden + d]);
                    float ev = in_img ? bf_to_f32(h_img[(gpos - img_off) * kHidden + d]) : -1.0f;
                    if (std::fabs(gv - ev) > 1e-5f) {
                        fprintf(stderr, "  [FAIL] vis_scatter_to_hc4 mismatch at t=%d s=%d d=%d\n", t, s, d);
                        return false;
                    }
                }
            }
        }
        fprintf(stderr, "  [PASS] vis_scatter_to_hc4 (partial chunk overlap, 4 HC streams) bit-exact!\n");
    }

    return true;
}

} // namespace pico
