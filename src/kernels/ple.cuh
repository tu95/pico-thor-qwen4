#pragma once
// Layer-1 PLE (Per-Layer N-gram Embedding) GPU projection, gating, and dilated-3 conv1d.

#include "../common.cuh"
#include "../weights.cuh"

namespace pico {

// Full Layer-1 PLE forward:
//   Input:  ple_emb [T, 2048] (from PleDiskReader), hyper [T, 8192] (in/out)
//   State:  conv_state [9, 8192] (most recent 9 gated_v_normed vectors in chronological order:
//           conv_state[0] = t-9, ..., conv_state[8] = t-1).
//   If update_state == true (prefill / decode): updates conv_state in-place with all T tokens.
//   If update_state == false (speculative verify): reads conv_state WITHOUT modifying it;
//     caller saves gated_v_normed [T, 8192] and calls ple_commit_state(..., n_accept) after verify!
void ple_forward(cublasHandle_t cublas,
                 const PleLayerWeights& ple,
                 const __nv_bfloat16* ple_emb,       // [T, 2048]
                 __nv_bfloat16* hyper,               // [T, 8192] (in/out: hyper += ple_out)
                 __nv_bfloat16* conv_state,          // [9, 8192]
                 __nv_bfloat16* scratch_key,         // [T, 8192]
                 __nv_bfloat16* scratch_val,         // [T, 2048]
                 __nv_bfloat16* scratch_gated,       // [T, 8192]
                 __nv_bfloat16* gated_normed_out,    // [T, 8192] (also saved for verify commit!)
                 __nv_bfloat16* fp8_scratch,         // >= 32 MiB if FP8 && T > 8
                 int T,
                 bool update_state,
                 cudaStream_t stream);

void ple_forward_batch(cublasHandle_t cublas,
                       const PleLayerWeights& ple,
                       const __nv_bfloat16* ple_emb,       // [B * blk, 2048]
                       __nv_bfloat16* hyper,               // [B * blk, 8192]
                       __nv_bfloat16* const* conv_states,  // [B] pointers to [9, 8192]
                       __nv_bfloat16* scratch_key,         // [B * blk, 8192]
                       __nv_bfloat16* scratch_val,         // [B * blk, 2048]
                       __nv_bfloat16* scratch_gated,       // [B * blk, 8192]
                       __nv_bfloat16* gated_normed_out,    // [B * blk, 8192]
                       __nv_bfloat16* fp8_scratch,
                       int B, int blk,
                       bool update_state,
                       cudaStream_t stream);

// Static-CUDA-Graph-safe 2D-grid batched PLE forward (reads conv_states from d_meta on-device!).
void ple_forward_batch_meta(cublasHandle_t cublas,
                            const PleLayerWeights& ple,
                            const __nv_bfloat16* ple_emb,       // [B * blk, 2048]
                            __nv_bfloat16* hyper,               // [B * blk, 8192]
                            const BatchStepMeta* d_meta,
                            __nv_bfloat16* scratch_key,         // [B * blk, 8192]
                            __nv_bfloat16* scratch_val,         // [B * blk, 2048]
                            __nv_bfloat16* scratch_gated,       // [B * blk, 8192]
                            __nv_bfloat16* gated_normed_out,    // [B * blk, 8192]
                            __nv_bfloat16* fp8_scratch,
                            int B, int blk,
                            bool update_state,
                            cudaStream_t stream);

// Commit n_accept (1..T) verified tokens' gated_v_normed into conv_state [9, 8192].
void ple_commit_state(__nv_bfloat16* conv_state,              // [9, 8192]
                      const __nv_bfloat16* gated_normed_buf,  // [>= n_accept, 8192]
                      int n_accept,
                      cudaStream_t stream);

// 2D-grid batched PLE commit across B slots (1 launch instead of B!).
void ple_commit_batch_meta(const BatchStepMeta* d_meta,
                           const __nv_bfloat16* gated_normed_base, // [B * verify_blk, 8192]
                           int B, int verify_blk,
                           cudaStream_t stream);

// Variable-length packed mixed decode+prefill PLE forward:
//   - Shares 1 key_proj + 1 value_proj across all T_tot = B_dec * blk_dec + sum(pf_items[i].len) tokens!
//   - Decode prefix [0 .. B_dec * blk_dec) uses existing batch_meta kernels (preserves verify dec_gnorm_out!).
//   - Each prefill item runs dilated conv + state commit on its own slot conv_state.
struct PleVarlenPfItem {
    int            tok_off    = 0;
    int            len        = 0;
    __nv_bfloat16* conv_state = nullptr; // [9, 8192]
};
void ple_forward_varlen(cublasHandle_t cublas,
                        const PleLayerWeights& ple,
                        const __nv_bfloat16* ple_emb,         // [T_tot, 2048]
                        __nv_bfloat16* hyper,                 // [T_tot, 8192] (in/out)
                        const BatchStepMeta* d_dec_meta,      // non-null if B_dec > 0
                        int B_dec, int blk_dec, bool dec_update_state,
                        const PleVarlenPfItem* pf_items, int n_pf,
                        __nv_bfloat16* scratch_key,           // [T_tot, 8192]
                        __nv_bfloat16* scratch_val,           // [T_tot, 2048]
                        __nv_bfloat16* scratch_gated,         // >= 1 MiB (ws_ple_gated_)
                        __nv_bfloat16* dec_gnorm_out,         // [T_dec, 8192] (ws_ple_gnorm_)
                        __nv_bfloat16* pf_gnorm_out,          // [T_tot, 8192] (ws_ple_gnorm_pf_)
                        __nv_bfloat16* fp8_scratch,
                        int T_tot,
                        cudaStream_t stream);

} // namespace pico
