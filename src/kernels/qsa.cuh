#pragma once
// 10-layer Qwen Sparse Attention (QSA) + Compressed-4 Indexer (cuBLAS Tensor Core!)
// + Tensor Core mma_f16 GQA-8 FlashAttention + FP8/BF16 KV Cache kernels.

#include "../common.cuh"
#include "../weights.cuh"

namespace pico {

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
                 const int32_t* d_pos_start = nullptr,
                 const int32_t* d_mrope_pos3 = nullptr,
                 int mrope_stride = 0,
                 int rope_delta = 0,
                 const int32_t* d_rope_delta = nullptr,
                 const float** out_deferred_scale = nullptr,
                 bool in_precomputed_amax = false);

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
                       cudaStream_t stream,
                       const int*     rope_deltas = nullptr);

// Static-CUDA-Graph-safe 3D-grid batched QSA forward (1 launch per phase across all B slots!).
// When is_tree == true: runs 0-ULP exact DDTree QSA verify (blk in 2..16) with path-specific indexer & ancestor attention!
void qsa_forward_batch_meta(cublasHandle_t cublas,
                            const QsaWeights& w,
                            const BatchStepMeta* d_meta,
                            int qsa_layer_idx,
                            const __nv_bfloat16* x_in,      // [B * blk, 2048]
                            __nv_bfloat16* out,             // [B * blk, 2048]
                            __nv_bfloat16* scratch_qgate,   // [B * blk, 8192]
                            __nv_bfloat16* scratch_k,       // [B * blk, 512]
                            __nv_bfloat16* scratch_v,       // [B * blk, 512]
                            __nv_bfloat16* scratch_iqk,     // [B * blk, 640]
                            __nv_bfloat16* scratch_attn_out,// [B * blk, 4096]
                            void*          scratch_idx_buf, // >= 32 MiB
                            int32_t*       scratch_topk_groups, // [B * blk, 512]
                            float*         scratch_split_o, // [B * blk * 16 * kQsaSplits * 256]
                            float*         scratch_split_ml,// [B * blk * 16 * kQsaSplits * 2]
                            __nv_bfloat16* fp8_scratch,
                            int B, int blk,                 // blk in 1..16
                            bool is_verify,
                            cudaStream_t stream,
                            bool is_tree = false);

void qsa_commit_tail(QsaLayerCache& cache,
                     int pos_start,
                     int n_accept,
                     cudaStream_t stream);

void qsa_commit_tail_batch_meta(const BatchStepMeta* d_meta,
                                int qsa_layer_idx,
                                int B,
                                cudaStream_t stream);

// Static-CUDA-Graph-safe batched DDTree QSA commit: copies winning accepted path KV + updates idx_k_comp & idx_k_tail!
void qsa_commit_tree_batch_meta(const BatchStepMeta* d_meta,
                                const __nv_bfloat16* w_iknorm,
                                int qsa_layer_idx,
                                int B, int verify_blk,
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

// Unit-test helper: compare L2-resident tiled streaming QSA Indexer vs full-buffer BF16 Indexer!
void qsa_test_indexer_tiled_compare(cublasHandle_t cublas,
                                    const __nv_bfloat16* scratch_iqk,
                                    const __nv_bfloat16* idx_k_comp,
                                    void* scratch_buf,
                                    size_t scratch_bytes,
                                    int32_t* topk_ref,
                                    int32_t* topk_tiled,
                                    int pos_start,
                                    int T,
                                    cudaStream_t stream);

// Unit-test helper: compare DDTree QSA prep + indexer + union + split1/split2 (N<=16) vs baseline linear smallt_batch!
void qsa_test_tree_vs_linear_compare(const __nv_bfloat16* qg_in,
                                     const __nv_bfloat16* k_in,
                                     const __nv_bfloat16* v_in,
                                     const __nv_bfloat16* iqk_in,
                                     const __nv_bfloat16* w_qnorm,
                                     const __nv_bfloat16* w_knorm,
                                     const __nv_bfloat16* w_iqnorm,
                                     const __nv_bfloat16* w_iknorm,
                                     const BatchStepMeta* d_meta_lin,
                                     const BatchStepMeta* d_meta_tree,
                                     void* scratch_idx,
                                     int32_t* topk_lin,
                                     int32_t* topk_tree,
                                     float* split_o,
                                     float* split_ml,
                                     __nv_bfloat16* out_lin,
                                     __nv_bfloat16* out_tree,
                                     int blk,
                                     cudaStream_t stream);

// Unit-test helper: run full DDTree QSA pipeline (prep + idx + topk + union + split1/split2) for N<=16!
void qsa_test_tree_only_run(const __nv_bfloat16* qg_in,
                            const __nv_bfloat16* k_in,
                            const __nv_bfloat16* v_in,
                            const __nv_bfloat16* iqk_in,
                            const __nv_bfloat16* w_qnorm,
                            const __nv_bfloat16* w_knorm,
                            const __nv_bfloat16* w_iqnorm,
                            const __nv_bfloat16* w_iknorm,
                            const BatchStepMeta* d_meta_tree,
                            void* scratch_idx,
                            int32_t* topk_tree,
                            float* split_o,
                            float* split_ml,
                            __nv_bfloat16* out_tree,
                            int blk,
                            cudaStream_t stream);

void qsa_test_linear_only_run(const __nv_bfloat16* qg_in,
                              const __nv_bfloat16* k_in,
                              const __nv_bfloat16* v_in,
                              const __nv_bfloat16* iqk_in,
                              const __nv_bfloat16* w_qnorm,
                              const __nv_bfloat16* w_knorm,
                              const __nv_bfloat16* w_iqnorm,
                              const __nv_bfloat16* w_iknorm,
                              const BatchStepMeta* d_meta_lin,
                              void* scratch_idx,
                              int32_t* topk_lin,
                              float* split_o,
                              float* split_ml,
                              __nv_bfloat16* out_lin,
                              int blk,
                              cudaStream_t stream);

// Unit-test helper: verify 100% bit-exactness & measure 10-layer ms of long-context (e.g. 131K)
// 256-bit v8 Score + 12-bit 2-pass SMEM-compact Top-512 vs 5-pass 8-bit reference (incl. overflow tie stress!).
bool qsa_test_long_idx_compare(cudaStream_t stream);

// Variable-length packed mixed decode+prefill QSA forward:
//   - Shares 1 q/k/v/iqk projection + 1 o_proj across T_tot tokens!
//   - Phase A: ALL decode + prefill prep + indexer Top-512 (writes only cache & topk, zero alias with attn!)
//   - Phase B: ALL decode + prefill attention (writes scratch_attn_out after k/v/iqk are 100% dead!)
struct QsaVarlenPfItem {
    int            tok_off      = 0;
    int            len          = 0;
    int            pos_start    = 0;
    QsaLayerCache  cache        = {};
    const int32_t* d_mrope_pos3 = nullptr;
    int            mrope_stride = 0;
    int            rope_delta   = 0;
};
void qsa_forward_varlen(cublasHandle_t cublas,
                        const QsaWeights& w,
                        const __nv_bfloat16* x_in,             // [T_tot, 2048]
                        __nv_bfloat16* out,                    // [T_tot, 2048]
                        const BatchStepMeta* d_dec_meta,       // non-null if B_dec > 0
                        int qsa_layer_idx,
                        int B_dec, int blk_dec, bool dec_is_verify, bool dec_is_tree,
                        const QsaVarlenPfItem* pf_items, int n_pf,
                        __nv_bfloat16* scratch_qgate,          // [T_tot, 8192]
                        __nv_bfloat16* scratch_k,              // [T_tot, 512]
                        __nv_bfloat16* scratch_v,              // [T_tot, 512]
                        __nv_bfloat16* scratch_iqk,            // [T_tot, 640]
                        __nv_bfloat16* scratch_attn_out,       // [T_tot, 4096]
                        void*          scratch_idx_buf,        // ws_shared_big_
                        size_t         scratch_idx_bytes,
                        int32_t*       scratch_topk_groups,    // [T_tot, 512]
                        float*         scratch_split_o,
                        float*         scratch_split_ml,
                        __nv_bfloat16* fp8_scratch,
                        int T_tot,
                        cudaStream_t stream,
                        const float** out_deferred_scale = nullptr,
                        bool in_precomputed_amax = false);

} // namespace pico
