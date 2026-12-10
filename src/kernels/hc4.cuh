#pragma once
// Qwen4 HC4 Hyper-Connection (Qwen4MoeTextGatedResidual) + hc_contract kernels.

#include "../common.cuh"
#include "../weights.cuh"

namespace pico {

// Full HC4 pre-stage:
//   xn = hc_norm(hyper)              [T, 8192] (skipped if skip_norm == true)
//   down = silu(W_down(xn) / 4)      [T, 256]
//   up = W_up(down)                  [T, 8192]
//   mixed = mean_{s=0..3}(xn[s] * sigmoid(up[s]))  [T, 2048]
//   if inject_w != nullptr: inject_w = 2 * sigmoid(W_inject(xn) / 4)  [T, 4] FP32
void hc4_mix(cublasHandle_t cublas,
             const HC4Weights& hc,
             const __nv_bfloat16* hyper,     // [T, 8192]
             __nv_bfloat16* mixed_out,       // [T, 2048]
             float* inject_w_out,            // [T, 4] or nullptr (final mixer)
             __nv_bfloat16* scratch_xn,      // [T, 8192]
             __nv_bfloat16* scratch_down,    // [T, 256]
             __nv_bfloat16* scratch_up,      // [T, 8192]
             __nv_bfloat16* fp8_scratch,     // >= 32 MiB if FP8 && T > 8
             int T,
             cudaStream_t stream,
             bool skip_norm = false);

// HC4 post-stage residual injection:
//   hyper[t, s, d] += block_out[t, d] * inject_w[t, s]
void hc4_inject_add(__nv_bfloat16* hyper,            // [T, 8192]
                    const __nv_bfloat16* block_out,  // [T, 2048]
                    const float* inject_w,           // [T, 4]
                    int T,
                    cudaStream_t stream);

// Fused HC4 residual injection + NEXT hc_norm(1+w) -> writes updated hyper AND next_scratch_xn!
// Saves reading hyper [T, 8192] a second time and cuts 78+ kernel launches per forward pass!
void hc4_inject_add_and_norm(__nv_bfloat16* hyper,            // [T, 8192] in/out
                             const __nv_bfloat16* block_out,  // [T, 2048]
                             const float* inject_w,           // [T, 4]
                             const __nv_bfloat16* next_norm,  // [8192]
                             __nv_bfloat16* next_scratch_xn,  // [T, 8192] out
                             int T,
                             cudaStream_t stream);

// Zero-copy source descriptor for fusing MoE gather-combine directly into Prefill HC4 inject+norm!
// Eliminates 38 x 67.1 MB = 2.55 GB ws_block_out DRAM round-trip per 8K chunk (0-ULP bit-exact!).
struct MoePrefillCombineSrc {
    const __nv_bfloat16* dn_out         = nullptr; // [n_pairs, 2048]
    const float*         down_s2        = nullptr; // [256]
    const int32_t*       topk_ids       = nullptr; // [T, 8]
    const float*         topk_w         = nullptr; // [T, 8]
    const int32_t*       pair_to_sorted = nullptr; // [T, 8]
    const __nv_bfloat16* sh_out         = nullptr; // [T, 2048] or nullptr
    const float*         sh_gate_raw    = nullptr; // [T] or nullptr
};

// L2-Resident Fused HC4 Inject + Next Mix (for Prefill T > 256, tiles T_sub=256 inside Thor's 24 MiB L2!):
//   hyper += block_out * inject_w_inout
//   mixed_out, inject_w_inout = next_hc.mix(hyper)
// Eliminates writing/reading 32 MiB xn and 32 MiB up from DRAM across 78 blocks (~60 ms saved at T=2048!).
void hc4_inject_and_mix(cublasHandle_t cublas,
                        const HC4Weights& next_hc,
                        __nv_bfloat16* hyper,                 // [T, 8192] in/out
                        const __nv_bfloat16* block_out,       // [T, 2048]
                        __nv_bfloat16* mixed_out,             // [T, 2048] out
                        float* inject_w_inout,                // [T, 4] in: prev inject_w, out: next inject_w
                        __nv_bfloat16* scratch_xn,            // >= [256, 8192]
                        __nv_bfloat16* scratch_down,          // >= [256, 256]
                        __nv_bfloat16* scratch_up,            // >= [256, 8192]
                        __nv_bfloat16* fp8_scratch,           // >= 8 MiB if FP8
                        int T,
                        cudaStream_t stream,
                        const AblateSubspace* ablate = nullptr,
                        const float* moe_part4 = nullptr,
                        const __nv_bfloat16* moe_sh_out = nullptr,
                        const float* moe_sh_gate = nullptr,
                        const float* block_out_scale = nullptr,
                        const MoePrefillCombineSrc* moe_prefill_src = nullptr,
                        const float* block_tok_scale = nullptr,
                        float* d_mixed_part_amax = nullptr,
                        bool* out_mixed_preamax = nullptr);

// DFlash2 aux hidden tap copy:
//   Copies next-layer attn_hyper_connection.mix output (ws_mixed [T, 2048])
//   into ws_aux_concat [T, 5 * 2048] at slot_offset (exact Qwen4-35B-A3B-Dflash2 tap contract!).
void hc4_copy_aux_tap(const __nv_bfloat16* mixed,        // [T, 2048]
                      __nv_bfloat16* aux_slot,           // [T, 5 * 2048]
                      int T,
                      int aux_stride,                    // 5 * 2048
                      int slot_offset,                   // tap * 2048
                      cudaStream_t stream);

// Exact FP32 rank-2 orthogonal subspace abliteration in-place on block_out [T, 2048]:
//   y <- y - (alpha0 * dot(u0, y)) * u0 - (alpha1 * dot(u1, y)) * u1
void hc4_ablate_subspace(__nv_bfloat16* block_out,   // [T, 2048] in/out
                         const float* u0,            // [2048] FP32 unit vector
                         const float* u1,            // [2048] FP32 unit vector
                         float alpha0,
                         float alpha1,
                         int T,
                         cudaStream_t stream);

// Legacy uniform stream-mean contraction (kept for reference/tests):
//   aux[t, d] = 0.25 * sum_{s=0..3} hyper[t, s, d]
void hc4_contract(const __nv_bfloat16* hyper,        // [T, 8192]
                  __nv_bfloat16* aux_slot,           // [T, 2048] (written at stride aux_stride)
                  int T,
                  int aux_stride,                    // e.g. 5 * 2048 for direct concat layout!
                  int slot_offset,                   // e.g. slot * 2048
                  cudaStream_t stream);

} // namespace pico
