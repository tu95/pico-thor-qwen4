#pragma once
// Native CUDA C++ / PTX DFlash2 Speculative Drafter (5 causal sliding-window layers +
// dynamic 2-tap group-16 grouped conv + rank-256 top-16 CandidateSelector).

#include "../common.cuh"
#include "../weights.cuh"

namespace pico {

constexpr int kDfSplits = 14; // Exact 2.0 waves on 14-SM Thor for dim3(14, 2) = 28 CTAs!

// Per-request sliding-window BF16 KV ring cache for DFlash2 (5 layers, window=2048, ring_cap=2064)
struct DFlash2KvRing {
    // Layout: [5, kDfRingCap, 2_kv_heads, 128] BF16 -> 5 * 2064 * 2 * 128 * 2 = 5.04 MiB each (K & V = 10.08 MiB)
    __nv_bfloat16* k_ring = nullptr;
    __nv_bfloat16* v_ring = nullptr;
    int ctx_len = 0; // positions [0 .. ctx_len-1] materialized in ring (last min(ctx_len, 2048) valid)
};

struct DFlash2Workspace {
    __nv_bfloat16* ctx_proj   = nullptr; // [max_ctx_chunk, 2048]
    __nv_bfloat16* ctx_k      = nullptr; // [max_ctx_chunk, 256]
    __nv_bfloat16* ctx_v      = nullptr; // [max_ctx_chunk, 256]
    __nv_bfloat16* residual   = nullptr; // [8, 2048]
    __nv_bfloat16* normed     = nullptr; // [8, 2048]
    __nv_bfloat16* conv_in    = nullptr; // [8, 2048]
    __nv_bfloat16* conv_coeff = nullptr; // [8, 512]
    __nv_bfloat16* q_buf      = nullptr; // [8, 2048]
    __nv_bfloat16* k_buf      = nullptr; // [8, 256]
    __nv_bfloat16* v_buf      = nullptr; // [8, 256]
    __nv_bfloat16* attn_out   = nullptr; // [8, 2048]
    __nv_bfloat16* proj_out   = nullptr; // [8, 2048]
    __nv_bfloat16* mlp_gate   = nullptr; // [8, 6144]
    __nv_bfloat16* mlp_up     = nullptr; // [8, 6144]
    float*         logits_f32 = nullptr; // [7, 248320]
    float*         topk_tmp_v = nullptr; // [B * 7, 128, 16]
    int32_t*       topk_tmp_i = nullptr; // [B * 7, 128, 16]
    int32_t*       cand_ids   = nullptr; // [7, 16]
    float*         unary_vals = nullptr; // [7, 16]
    __nv_bfloat16* sel_h      = nullptr; // [7, 256]
    int32_t*       block_ids  = nullptr; // [8]
    int32_t*       draft_out  = nullptr; // [B * 7]
    float*         q_rows_out = nullptr; // [B * 7, 16]
    float*         uniforms   = nullptr; // [B * 7]
    float*         split_o    = nullptr; // [8 * 16 * kDfSplits * 128] FP32 (Split-KV DFlash2 attn)
    float*         split_ml   = nullptr; // [8 * 16 * kDfSplits * 2]   FP32
};

// Materialize committed target aux hidden states [n_tok, 5 * 2048] at positions [pos_start .. pos_start + n_tok - 1]
// into DFlash2's 5-layer sliding-window KV ring!
void dflash2_materialize_ctx_kv(cublasHandle_t cublas,
                                const DFlash2Weights& df,
                                DFlash2KvRing& ring,
                                DFlash2Workspace& ws,
                                const __nv_bfloat16* aux_concat, // [n_tok, 10240]
                                __nv_bfloat16* fp8_scratch,
                                int pos_start,
                                int n_tok,
                                cudaStream_t stream);

// Batched ctx KV materialization across B active slots (shares df.fc 42 MiB & 5x k/v_proj ONCE across B slots!).
void dflash2_materialize_ctx_kv_batch(cublasHandle_t cublas,
                                      const DFlash2Weights& df,
                                      DFlash2KvRing* const* rings,          // [B]
                                      DFlash2Workspace& ws,
                                      __nv_bfloat16* aux_concat_base,       // [kMaxChunk, 10240] (rows 0..31 src, 32..63 packed)
                                      __nv_bfloat16* fp8_scratch,
                                      int B,
                                      const int* h_bidx,                    // [B] slot index inside aux_concat [0..3]
                                      const int* h_pos_starts,              // [B]
                                      const int* h_n_toks,                  // [B]
                                      cudaStream_t stream);

// Run 5-layer DFlash2 forward + Target lm_head Top-16 + Rank-256 CandidateSelector walk
// to draft 7 tokens [draft_out[0..6]] given anchor_token at position pos_anchor!
// Outputs written on device into ws.draft_out[7], ws.cand_ids[7,16], ws.q_rows_out[7,16].
// If d_meta != nullptr, anchor_token, pos_anchor, and temperature are read on-device (100% static CUDA Graph!).
void dflash2_draft_block(cublasHandle_t cublas,
                         const DFlash2Weights& df,
                         const __nv_bfloat16* target_embed, // [248320, 2048]
                         const DenseMat& target_lm_head,    // [248320, 2048]
                         const DFlash2KvRing& ring,
                         DFlash2Workspace& ws,
                         __nv_bfloat16* fp8_scratch,
                         int32_t anchor_token,
                         int pos_anchor,
                         bool greedy,
                         float temperature,
                         const float h_uniforms[kDfDrafts], // only used when !greedy && non-null
                         cudaStream_t stream,
                         const StepMeta* d_meta = nullptr);

// Batched DFlash2 draft for B concurrent slots (B in 1..kMaxSlots):
// Shares all 5 DFlash2 layers' dense projections (470 MiB) + target lm_head (485 MiB) ONCE across all B slots!
// Outputs written contiguously into ws.draft_out[B*7], ws.cand_ids[B*7, 16], ws.q_rows_out[B*7, 16].
void dflash2_draft_batch(cublasHandle_t cublas,
                         const DFlash2Weights& df,
                         const __nv_bfloat16* target_embed,
                         const DenseMat& target_lm_head,
                         const DFlash2KvRing* const* rings, // [B]
                         DFlash2Workspace& ws,              // sized for kMaxSlots
                         __nv_bfloat16* fp8_scratch,
                         int B,
                         const int32_t* h_anchors,          // [B]
                         const int*     h_pos_anchors,      // [B]
                         const uint8_t* h_greedy,           // [B] (1=greedy, 0=stochastic)
                         const float*   h_temperatures,     // [B]
                         const float*   h_uniforms_flat,    // [B*7] pinned (nullable if all greedy)
                         cudaStream_t stream);

// Unit-test helper: compare GQA-8 Shared-KV Tensor Core sliding attn vs exact FP32 scalar reference!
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
                               cudaStream_t stream);

} // namespace pico
