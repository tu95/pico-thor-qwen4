#pragma once
// Fast sm_110a dense linear (BF16 & FP8-E4M3), embedding lookup, and LM head / top-K kernels.

#include "../common.cuh"
#include "../weights.cuh"

namespace pico {

// Shared Blackwell sm_110a cuBLASLt handle, 32 MiB workspace, and cached tcgen05 heuristics
// for FP8 (249 TFLOPS) and Native NVFP4 (336 TFLOPS) GEMMs!
struct LtContext {
    cublasLtHandle_t handle = nullptr;
    void*  workspace        = nullptr;
    size_t workspace_bytes  = 0;
    float* d_one            = nullptr; // device 1.0f scalar
    float* d_part_amax      = nullptr; // [128] FP32 partial amax scratch
    float* d_x_scale        = nullptr; // [1]   FP32 dynamic activation scale
};
LtContext& lt_context();
void lt_warmup_prefill_plans(void* ext_tune_buf = nullptr, size_t ext_tune_bytes = 0);

// Blackwell tcgen05 BF16 GEMM -> BF16 out (cuBLASLt autotuned for 14-SM Thor!):
// Row-major: Y_bf16[M, N] = X_bf16[M, K] @ W_bf16[N, K]^T
void lt_bf16_gemm_bf16out(const __nv_bfloat16* W_bf16,
                          const __nv_bfloat16* X_bf16,
                          __nv_bfloat16* Y_bf16,
                          int M, int N, int K,
                          cudaStream_t stream);

// Blackwell tcgen05 FP8-E4M3 GEMM -> BF16 out (249 TFLOPS on Thor!):
// Row-major: Y_bf16[M_pad, N] = (X_fp8[M_pad, K] @ W_fp8[N, K]^T) * (*d_a_scale) * (*d_b_scale)
// Requires M_pad % 16 == 0, N % 16 == 0, K % 16 == 0.
void lt_fp8_gemm_bf16out(const uint8_t* W_fp8,
                         const uint8_t* X_fp8,
                         __nv_bfloat16* Y_bf16,
                         const float* d_a_scale,
                         const float* d_b_scale,
                         int M_pad, int N, int K,
                         cudaStream_t stream);

// Blackwell tcgen05 FP8-E4M3 GEMM -> FP8-E4M3 out (249 TFLOPS + 2x smaller L2 output!):
// Row-major: Y_fp8[M_pad, N] = fp8((X_fp8[M_pad, K] @ W_fp8[N, K]^T) * (*d_a_scale) * (*d_b_scale) * (*d_d_scale))
// Requires M_pad % 16 == 0, N % 16 == 0, K % 16 == 0.
void lt_fp8_gemm_fp8out(const uint8_t* W_fp8,
                        const uint8_t* X_fp8,
                        uint8_t* Y_fp8,
                        const float* d_a_scale,
                        const float* d_b_scale,
                        const float* d_d_scale,
                        int M_pad, int N, int K,
                        cudaStream_t stream);

// Blackwell tcgen05 Native NVFP4 (E2M1 + 128x4 swizzled VEC16 UE4M3 scales) GEMM -> BF16 out (336 TFLOPS!):
// Row-major: Y_bf16[M_pad, N] = X_nvfp4[M_pad, K] @ W_nvfp4[N, K]^T
// Requires M_pad % 16 == 0, N % 16 == 0, K % 64 == 0.
void lt_nvfp4_gemm_bf16out(const uint8_t* W_codes,
                           const uint8_t* W_scales,
                           const uint8_t* X_codes,
                           const uint8_t* X_scales,
                           __nv_bfloat16* Y_bf16,
                           int M_pad, int N, int K,
                           cudaStream_t stream);

// Multi-stream concurrent variant (slot in 0..7 uses isolated MatmulDesc + 4 MiB workspace slice!)
void lt_nvfp4_gemm_bf16out_slot(int slot,
                                const uint8_t* W_codes,
                                const uint8_t* W_scales,
                                const uint8_t* X_codes,
                                const uint8_t* X_scales,
                                __nv_bfloat16* Y_bf16,
                                int M_pad, int N, int K,
                                cudaStream_t stream);

// Runtime check: returns true iff loaded libcublasLt >= 13.4.0 (native Blackwell Grouped NVFP4 VEC16_UE4M3 support!)
bool lt_nvfp4_grouped_supported();

// Zero-sync Blackwell sm_110a Grouped NVFP4 GEMM (cuBLASLt >= 13.4.0, CUBLASLT_BATCH_MODE_GROUPED):
// All pointer arrays and dimension arrays live on GPU! Zero host sync, zero H2D, 100% CUDA Graph safe!
// Col-major per group g in 0..G-1: D[g][N, M_g] = A[g][K, N]^T @ B[g][K, M_g], beta=0, C=nullptr.
// slot in 0..15 caches MatmulDesc + GroupedMatrixLayouts + Heuristic (zero per-call descriptor churn!).
void lt_nvfp4_grouped_gemm_bf16out(int slot,
                                   int G, int N, int K, int avg_m,
                                   const void* const* d_A_ptrs,
                                   const void* const* d_As_ptrs,
                                   const void* const* d_B_ptrs,
                                   const void* const* d_Bs_ptrs,
                                   void* const* d_D_ptrs,
                                   const int32_t* d_m_arr,
                                   const int32_t* d_n_arr,
                                   const int32_t* d_k_arr,
                                   const int32_t* d_lda_arr,
                                   const int32_t* d_ldb_arr,
                                   const int32_t* d_ldd_arr,
                                   cudaStream_t stream);

// Scratch buffer for FP8 prefill (M > 8): allocate >= 52 MiB once in engine workspace.
// Returns true ONLY if skip_row_scale==true AND the Blackwell cuBLASLt FP8 path ran without applying W.row_scale
// (in which case the caller MUST multiply output column n by W.row_scale[n] in its fused consumer kernel!).
bool dense_linear(cublasHandle_t cublas,
                  const DenseMat& W,
                  const __nv_bfloat16* X,   // [M, K]
                  __nv_bfloat16* Y,         // [M, N]
                  int M,
                  __nv_bfloat16* fp8_dequant_scratch, // required if W.dtype==FP8 && M > 8
                  cudaStream_t stream,
                  bool accumulate = false,
                  bool skip_row_scale = false,
                  bool precomputed_amax = false,
                  bool out_padded16 = false);

// Fast FP8 small-M (M <= 32) linear with fused epilogue Y = silu((X @ W^T) * 0.25) for hc.down [256, 8192].
// Returns true if executed with fused silu(x/4); false if caller should fall back to dense_linear + silu.
bool dense_linear_silu_div4_smallm(const DenseMat& W,
                                   const __nv_bfloat16* X,
                                   __nv_bfloat16* Y,
                                   int M,
                                   __nv_bfloat16* fp8_scratch,
                                   cudaStream_t stream);

// Fast fused FP8 small-M (M <= 32) Gate+Up+SiLU: Y = silu(X @ W_gate^T) * (X @ W_up^T).
// Reads X ONCE and eliminates the second GEMM launch + silu_mul launch + intermediate up buffer!
bool dense_linear_silu_gate_up_smallm(const DenseMat& W_gate,
                                      const DenseMat& W_up,
                                      const __nv_bfloat16* X,
                                      __nv_bfloat16* Y,
                                      int M,
                                      cudaStream_t stream);

// Fast fused 3-way & 4-way FP8 small-M (M <= 32) parallel projections sharing the exact same X[M, K]!
// Eliminates small-matrix launch & wave-tail overhead (e.g. QSA q+k+v+iqk = 1232=88*14 CTAs exact waves!).
bool dense_linear_2way_smallm(const DenseMat& W0, __nv_bfloat16* Y0,
                              const DenseMat& W1, __nv_bfloat16* Y1,
                              const __nv_bfloat16* X,
                              int M,
                              cudaStream_t stream);

bool dense_linear_3way_smallm(const DenseMat& W0, __nv_bfloat16* Y0,
                              const DenseMat& W1, __nv_bfloat16* Y1,
                              const DenseMat& W2, __nv_bfloat16* Y2,
                              const __nv_bfloat16* X,
                              int M,
                              cudaStream_t stream);

bool dense_linear_4way_smallm(const DenseMat& W0, __nv_bfloat16* Y0,
                              const DenseMat& W1, __nv_bfloat16* Y1,
                              const DenseMat& W2, __nv_bfloat16* Y2,
                              const DenseMat& W3, __nv_bfloat16* Y3,
                              const __nv_bfloat16* X,
                              int M,
                              cudaStream_t stream);

// Pre-quantized BF16 -> FP8 activation descriptor for zero-redundancy sibling projections
// (e.g. GDN in_proj_qkv + in_proj_z, QSA q + k + v + idx_qk, PLE key + value during T >= 64 prefill!).
struct Fp8QuantAct {
    uint8_t* x_fp8 = nullptr;
    const float* d_x_scale = nullptr;
    __nv_bfloat16* tail_scratch = nullptr;
    size_t tail_bytes = 0;
    int M = 0;
    int M_pad = 0;
    int K = 0;
};

// Quantize BF16 X[M, K] ONCE into fp8_scratch (0 extra VRAM); returns true if ready for dense_linear_prequant_fp8.
bool dense_quantize_x_fp8(const __nv_bfloat16* X,
                          int M, int K,
                          __nv_bfloat16* fp8_scratch,
                          Fp8QuantAct& out,
                          cudaStream_t stream,
                          bool precomputed_amax = false);

// Execute FP8 linear reusing pre-quantized X (bit-exact with dense_linear, eliminates repeated amax+quant passes!).
bool dense_linear_prequant_fp8(cublasHandle_t cublas,
                               const DenseMat& W,
                               const Fp8QuantAct& qx,
                               const __nv_bfloat16* X_bf16_fallback,
                               __nv_bfloat16* Y,
                               cudaStream_t stream,
                               bool accumulate = false,
                               bool skip_row_scale = false,
                               bool out_padded16 = false);

// On-the-fly rowwise BF16 -> NVFP4 (E2M1 codes [N, K/2] + linear UE4M3 scales [N, K/16] + F32 row_s2 [N]).
// Used by ModelWeights::load (DFlash2 + shadow drafter lm_head) and kernel self-tests.
void nvfp4_quantize_bf16_rowwise(const __nv_bfloat16* src,
                                 uint8_t* dst_codes,
                                 uint8_t* dst_scales,
                                 float* dst_row_s2,
                                 int N, int K,
                                 cudaStream_t stream);

void nvfp4_dequant_to_bf16(const uint8_t* codes,
                           const uint8_t* scales,
                           const float* row_s2,
                           __nv_bfloat16* dst,
                           int N, int K,
                           cudaStream_t stream);

void fp8_dequant_to_bf16(const uint8_t* src,
                         const float* row_scale,
                         __nv_bfloat16* dst,
                         int N, int K,
                         cudaStream_t stream);

// Pure BF16 linear [M, K] x [N, K]^T -> [M, N] (BF16 or FP32 out).
void bf16_linear(cublasHandle_t cublas,
                 const __nv_bfloat16* W,    // [N, K]
                 const __nv_bfloat16* X,    // [M, K]
                 __nv_bfloat16* Y,          // [M, N]
                 int M, int N, int K,
                 cudaStream_t stream,
                 bool accumulate = false);

void bf16_linear_f32out(cublasHandle_t cublas,
                        const __nv_bfloat16* W, // [N, K]
                        const __nv_bfloat16* X, // [M, K]
                        float* Y,               // [M, N]
                        int M, int N, int K,
                        cudaStream_t stream);

// LM head: [M, 2048] -> [M, 248320] FP32 logits (supports BF16 or FP8 lm_head!).
void lm_head_f32(cublasHandle_t cublas,
                 const DenseMat& lm_head,
                 const __nv_bfloat16* X,    // [M, 2048]
                 float* logits,             // [M, 248320]
                 int M,
                 __nv_bfloat16* dequant_scratch, // >= 16 MiB if FP8 && M > 8
                 cudaStream_t stream);

// Static-CUDA-Graph-safe GPU presence/frequency/repetition penalties (fast 1-cycle no-op when inactive!).
void gpu_apply_penalties_batch_f32(float* logits,               // [B * blk, V] FP32 (in-place)
                                   const int32_t* verify_ids,   // [B * blk] or nullptr (draft tokens for blk > 1)
                                   const BatchStepMeta* d_meta,
                                   int B, int blk, int V,
                                   cudaStream_t stream);

// Exact global argmax per row over [M, V] FP32 logits (vectorized float4).
void argmax_rows_f32(const float* logits, int32_t* out_ids, int M, int V, cudaStream_t stream);

// Exact global top-K (K <= 16) per row over [M, V] FP32 logits (used by DFlash2).
// tmp_vals / tmp_ids: scratch >= M * 256 * K floats / ints.
void topk_rows_f32(const float* logits,
                   int32_t* out_ids,        // [M, K]
                   float* out_vals,         // [M, K]
                   float* tmp_vals,
                   int32_t* tmp_ids,
                   int M, int V, int K,
                   cudaStream_t stream);

// Exact GPU Radix Top-K (1 <= K <= 256) + Stochastic Sampling / Speculative Rejection Verify (P0):
//   - Zero host logits transfer!
//   - Scratch buffer: >= 4 MiB (e.g. ws_shared_big_ which is 192 MiB and idle after Layer 39).
//   - Static CUDA Graph safe: reads per-slot temperature/top_p/top_k/greedy/u_acc/u_res/slot_cand/slot_qrows
//     from d_meta on-device!
void gpu_spec_verify_sample_batch(const float* logits,        // [B * blk, V] FP32
                                  const int32_t* verify_ids,  // [B * blk] (row b*blk+1..b*blk+blk-1 = drafts)
                                  const BatchStepMeta* d_meta,
                                  VerifyResult* out_res,      // [B]
                                  void* scratch_buf,          // >= 4 MiB
                                  int B, int blk, int V,
                                  cudaStream_t stream);

// Exact GPU stochastic / greedy sampling for B independent rows (blk == 1 decode or prefill first token):
//   Writes sampled token ID into out_ids[0..B-1].
void gpu_sample_rows_batch(const float* logits,               // [B, V] FP32
                           const BatchStepMeta* d_meta,
                           int32_t* out_ids,                  // [B]
                           void* scratch_buf,                 // >= 2 MiB
                           int B, int V,
                           cudaStream_t stream);

// Exact GPU stochastic / greedy sampling for DDTree verify (B * N rows -> out_ids[B * N], 100% lossless!):
void gpu_sample_tree_rows_batch(const float* logits,          // [B * N, V] FP32
                                const BatchStepMeta* d_meta,
                                int32_t* out_ids,             // [B * N]
                                void* scratch_buf,            // >= 8 MiB
                                int B, int N, int V,
                                cudaStream_t stream);

// Unit-test helper: exact Radix Top-K (K <= 256) direct output for selftest verification!
void gpu_topk_radix_rows_f32(const float* logits,
                             int32_t* out_ids,                // [M, K]
                             float* out_vals,                 // [M, K]
                             void* scratch_buf,               // >= 4 MiB
                             int M, int V, int K,
                             cudaStream_t stream);

// Embedding lookup: token_ids [T] -> out [T, 2048] BF16 (or expanded [T, 4, 2048] for HC4).
void embed_lookup_bf16(const __nv_bfloat16* embed_table,
                       const int32_t* token_ids,
                       __nv_bfloat16* out,
                       int T,
                       bool expand_hc4,
                       cudaStream_t stream);

// Plain RMSNorm (w, NOT 1+w!) used by DFlash2: out = x * rsqrt(mean(x^2)+eps) * w
void rmsnorm_plain_bf16(const __nv_bfloat16* x,
                        const __nv_bfloat16* w,
                        __nv_bfloat16* out,
                        int T, int D,
                        cudaStream_t stream);

// Plain fused residual add + RMSNorm: residual += x; out = rmsnorm(residual, w)
void add_rmsnorm_plain_bf16(__nv_bfloat16* residual,
                            const __nv_bfloat16* x,
                            const __nv_bfloat16* w,
                            __nv_bfloat16* out,
                            int T, int D,
                            cudaStream_t stream);

} // namespace pico
