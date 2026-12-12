#pragma once
// 30-layer Gated DeltaNet (GDN) kernels:
//   - T < 64:  1-wave register-resident FP32 recurrence (decode T=1, verify T=8, short prefill)
//   - T >= 64: Chunk-64 Parallel WY-Representation Blackwell Tensor Core GDN (15x faster prefill!)

#include "../common.cuh"
#include "../weights.cuh"

namespace pico {

// Full GDN layer forward:
//   S_state layout: [32, Dv=128, Dk=128] FP32 (coalesced along Dk=128!)
//   conv_state layout: [3, 8192] BF16 (chronological: [0]=t-3, [1]=t-2, [2]=t-1)
//   chunk_scratch: >= 112 MiB workspace (used when T >= 64 for Chunk-64 Tensor Core WY GDN; may be nullptr if T < 64)
void gdn_forward(cublasHandle_t cublas,
                 const GdnWeights& w,
                 const __nv_bfloat16* x_in,       // [T, 2048]
                 __nv_bfloat16* out,              // [T, 2048]
                 float* S_state,                  // [32, 128, 128] FP32
                 __nv_bfloat16* conv_state,       // [3, 8192] BF16
                 __nv_bfloat16* scratch_qkv_raw,  // [T, 8192]
                 __nv_bfloat16* scratch_qkv_act,  // [T, 8192]
                 __nv_bfloat16* scratch_z,        // [T, 4096]
                 float*         scratch_a,        // [T, 32]
                 float*         scratch_b,        // [T, 32]
                 __nv_bfloat16* scratch_out_v,    // [T, 4096]
                 __nv_bfloat16* fp8_scratch,      // >= 32 MiB if FP8 && T > 8
                 void*          chunk_scratch,    // >= 112 MiB if T >= 64
                 const GdnVerifyTrace* trace_out, // non-null when update_state == false or deferred S writeback
                 int T,
                 bool update_state,
                 cudaStream_t stream,
                 bool defer_write = false,
                 const int32_t* d_gdn_pending = nullptr,
                 const float** out_deferred_scale = nullptr,
                 const float** out_deferred_tok_scale = nullptr,
                 bool in_precomputed_amax = false,
                 float* scratch_out_tok_sc = nullptr);

void gdn_forward_batch(cublasHandle_t cublas,
                       const GdnWeights& w,
                       const __nv_bfloat16* x_in,          // [B * blk, 2048]
                       __nv_bfloat16* out,                 // [B * blk, 2048]
                       float* const* S_states,             // [B] pointers to [32, 128, 128]
                       __nv_bfloat16* const* conv_states,  // [B] pointers to [3, 8192]
                       __nv_bfloat16* scratch_qkv_raw,     // [B * blk, 8192]
                       __nv_bfloat16* scratch_qkv_act,     // [B * blk, 8192]
                       __nv_bfloat16* scratch_z,           // [B * blk, 4096]
                       float*         scratch_a,           // [B * blk, 32]
                       float*         scratch_b,           // [B * blk, 32]
                       __nv_bfloat16* scratch_out_v,       // [B * blk, 4096]
                       __nv_bfloat16* fp8_scratch,
                       const GdnVerifyTrace* const* traces,// [B] pointers (when !update_state)
                       int B, int blk,
                       bool update_state,
                       cudaStream_t stream);

// Static-CUDA-Graph-safe 3D-grid batched GDN forward (reads per-slot pointers from d_meta on-device!).
// When is_tree == true: runs exact Incidence-Algebra Tree WY-16 (blk in 2..16, 0-ULP exact along every tree path!).
void gdn_forward_batch_meta(cublasHandle_t cublas,
                            const GdnWeights& w,
                            const __nv_bfloat16* x_in,          // [B * blk, 2048]
                            __nv_bfloat16* out,                 // [B * blk, 2048]
                            const BatchStepMeta* d_meta,
                            int gdn_layer_idx,
                            __nv_bfloat16* scratch_qkv_raw,     // [B * blk, 8192]
                            __nv_bfloat16* scratch_qkv_act,     // [B * blk, 8192]
                            __nv_bfloat16* scratch_z,           // [B * blk, 4096]
                            float*         scratch_a,           // [B * blk, 32]
                            float*         scratch_b,           // [B * blk, 32]
                            __nv_bfloat16* scratch_out_v,       // [B * blk, 4096]
                            __nv_bfloat16* fp8_scratch,
                            void*          wy8_scratch,         // >= B * 800 KiB (e.g. ws_shared_big_)
                            int B, int blk,
                            bool update_state,
                            cudaStream_t stream,
                            bool defer_write = false,
                            bool is_tree = false);

// Flush deferred GDN S_state updates (n_pending in 1..7) from trace without touching conv_state!
void gdn_flush_deferred_state(float* S_state,
                              const GdnVerifyTrace& trace,
                              int n_pending,
                              cudaStream_t stream);

// Async post-verify commit for a single GDN layer (256-bit v8.u32 S_state!)
void gdn_commit_state(float* S_state,                 // [32, 128, 128] FP32
                      __nv_bfloat16* conv_state,      // [3, 8192] BF16
                      const GdnVerifyTrace& trace,
                      int n_accept,
                      cudaStream_t stream);

// 3D-grid batched post-verify GDN commit across B slots (1 conv + 1 v8.u32 S_state launch per layer!)
void gdn_commit_batch_meta(const BatchStepMeta* d_meta,
                           int gdn_layer_idx,
                           int B,
                           cudaStream_t stream);

// Unit-test helper: compare 256-bit v8 commit kernel vs serial FP32 recurrence!
void gdn_test_commit_v8(float* S_ref,
                        float* S_v8,
                        const __nv_bfloat16* k_tr,
                        const __nv_bfloat16* v_tr,
                        const float* g_tr,
                        const float* beta_tr,
                        int n_accept,
                        cudaStream_t stream);

// Unit-test helper: compare serial recurrence vs Chunk-64 Tensor Core WY recurrence directly!
void gdn_test_recurrence(cublasHandle_t cublas,
                         float* S_state,
                         const __nv_bfloat16* qkv_act,
                         const float* g_buf,
                         const float* beta_buf,
                         __nv_bfloat16* out_v,
                         void* chunk_scratch,
                         int T,
                         bool use_chunk64,
                         cudaStream_t stream);

// Unit-test helper: compare read-only serial recurrence vs Exact-FP32 v8 WY-8 (T=2..8)!
void gdn_test_wy8(const float* S_state,
                  __nv_bfloat16* qkv_act_inout,
                  const float* g_buf,
                  const float* beta_buf,
                  __nv_bfloat16* out_ref,
                  __nv_bfloat16* out_wy8,
                  void* scratch_392k,
                  int T,
                  cudaStream_t stream);

// Unit-test helper: verify Exact-FP32 Tree Conv1D + Tree WY-16 (N<=16) on an arbitrary branching tree!
void gdn_test_wy16_tree(const __nv_bfloat16* qkv_raw,
                        const __nv_bfloat16* conv_w,
                        const float* g_buf,
                        const float* beta_buf,
                        const BatchStepMeta* d_meta,
                        __nv_bfloat16* qkv_act_tmp,
                        __nv_bfloat16* out_tree,
                        void* scratch_1m,
                        int N,
                        cudaStream_t stream);

// Variable-length packed mixed decode+prefill GDN forward:
//   - Shares 1 in_proj_qkv + 1 in_proj_z + 1 in_proj_a/b + 1 out_proj across T_tot tokens!
//   - Decode prefix [0 .. B_dec * blk_dec) uses batch_meta kernels (T1-v8 / WY-8 / Tree-WY-16).
//   - Each prefill item runs Chunk-64 WY (len>=64) or recurrence (len<64) on its own slot state.
struct GdnVarlenPfItem {
    int            tok_off    = 0;
    int            len        = 0;
    float*         S_state    = nullptr; // [32, 128, 128]
    __nv_bfloat16* conv_state = nullptr; // [3, 8192]
};
void gdn_forward_varlen(cublasHandle_t cublas,
                        const GdnWeights& w,
                        const __nv_bfloat16* x_in,             // [T_tot, 2048]
                        __nv_bfloat16* out,                    // [T_tot, 2048]
                        const BatchStepMeta* d_dec_meta,       // non-null if B_dec > 0
                        int gdn_layer_idx,
                        int B_dec, int blk_dec, bool dec_update_state,
                        const GdnVarlenPfItem* pf_items, int n_pf,
                        __nv_bfloat16* scratch_qkv_raw,        // [T_tot, 8192]
                        __nv_bfloat16* scratch_qkv_act,        // [>= max(T_dec, 64), 8192]
                        __nv_bfloat16* scratch_z,              // [T_tot, 4096]
                        float*         scratch_a,              // [T_tot, 32]
                        float*         scratch_b,              // [T_tot, 32]
                        __nv_bfloat16* scratch_out_v,          // [>= 2048, 4096]
                        __nv_bfloat16* fp8_scratch,
                        void*          chunk_scratch,          // ws_shared_big_
                        int T_tot,
                        cudaStream_t stream,
                        const float** out_deferred_scale = nullptr,
                        const float** out_deferred_tok_scale = nullptr,
                        bool in_precomputed_amax = false,
                        float* scratch_out_tok_sc = nullptr);

} // namespace pico
