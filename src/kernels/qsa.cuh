#pragma once
// 10-layer Qwen Sparse Attention (QSA) + Compressed-4 Indexer (cuBLAS Tensor Core!)
// + Tensor Core mma_f16 GQA-8 FlashAttention + FP8/BF16 KV Cache kernels.

#include "../common.cuh"
#include "../weights.cuh"

namespace pico {

constexpr int kQsaSplits = 14; // Exact 2.0 waves on 14-SM Thor for dim3(14, 2) = 28 CTAs!

enum class KvDType : uint8_t {
    FP8  = 0,  // F8_E4M3 [max_ctx, 2, 256] + F16 scale [max_ctx, 2] -> 10.3 KiB/tok across 10 layers
    BF16 = 1,  // BF16    [max_ctx, 2, 256]                          -> 20.0 KiB/tok across 10 layers
};

struct QsaLayerCache {
    KvDType kv_dtype = KvDType::FP8;
    int max_ctx = 0;

    uint8_t* k_fp8 = nullptr;
    uint8_t* v_fp8 = nullptr;
    __half*  k_scale = nullptr;
    __half*  v_scale = nullptr;
    __nv_bfloat16* k_bf16 = nullptr;
    __nv_bfloat16* v_bf16 = nullptr;

    __nv_bfloat16* idx_k_comp = nullptr;       // [max_ctx/4, 128] BF16
    __nv_bfloat16* idx_k_tail = nullptr;       // [4, 128] BF16
    __nv_bfloat16* idx_k_verify_raw = nullptr; // [8, 128] BF16
};

// Full QSA layer forward for one contiguous sequence span [pos_start .. pos_start + T - 1].
// scratch_idx_scores: shared >= 128 MiB workspace (used tiled for cuBLAS indexer GEMM!)
void qsa_forward(cublasHandle_t cublas,
                 const QsaWeights& w,
                 QsaLayerCache& cache,
                 const __nv_bfloat16* x_in,          // [T, 2048]
                 __nv_bfloat16* out,                 // [T, 2048]
                 __nv_bfloat16* scratch_qgate,       // [T, 8192]
                 __nv_bfloat16* scratch_k,           // [T, 512]
                 __nv_bfloat16* scratch_v,           // [T, 512]
                 __nv_bfloat16* scratch_iqk,         // [T, 640]
                 __nv_bfloat16* scratch_attn_out,    // [T, 4096]
                 void*          scratch_idx_buf,     // >= 128 MiB workspace
                 size_t         scratch_idx_bytes,
                 int32_t*       scratch_topk_groups, // [T, 512]
                 float*         scratch_split_o,     // [T, 16, kQsaSplits, 256]
                 float*         scratch_split_ml,    // [T, 16, kQsaSplits, 2]
                 __nv_bfloat16* fp8_scratch,         // >= 32 MiB if FP8 && T > 8
                 int pos_start,
                 int T,
                 bool is_verify,
                 cudaStream_t stream,
                 const int32_t* d_pos_start = nullptr);

void qsa_forward_batch(cublasHandle_t cublas,
                       const QsaWeights& w,
                       QsaLayerCache* const* caches,   // [B]
                       const __nv_bfloat16* x_in,      // [B * blk, 2048]
                       __nv_bfloat16* out,             // [B * blk, 2048]
                       __nv_bfloat16* scratch_qgate,   // [B * blk, 8192]
                       __nv_bfloat16* scratch_k,       // [B * blk, 512]
                       __nv_bfloat16* scratch_v,       // [B * blk, 512]
                       __nv_bfloat16* scratch_iqk,     // [B * blk, 640]
                       __nv_bfloat16* scratch_attn_out,// [B * blk, 4096]
                       void*          scratch_idx_buf,
                       size_t         scratch_idx_bytes,
                       int32_t*       scratch_topk_groups,
                       float*         scratch_split_o,
                       float*         scratch_split_ml,
                       __nv_bfloat16* fp8_scratch,
                       const int*     pos_starts,      // [B]
                       int B, int blk,                 // blk <= 8
                       bool is_verify,
                       cudaStream_t stream);

void qsa_commit_tail(QsaLayerCache& cache,
                     int pos_start,
                     int n_accept,
                     cudaStream_t stream);

// Unit-test helper: compare Blackwell tcgen05 (Dense & Sparse Union-32) vs exact FP32 direct kernel!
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
                           cudaStream_t stream);

// Unit-test helper: compare T=1..8 Shared-KV Split-14 FlashAttention vs exact FP32 direct kernel!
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
                            cudaStream_t stream);

} // namespace pico
