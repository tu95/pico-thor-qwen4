#pragma once
// Sparse MoE (256 NVFP4 experts top-8 + BF16/FP8 Shared Expert) kernels for Thor sm_110a.

#include "../common.cuh"
#include "../weights.cuh"

namespace pico {

struct MoeWorkspace {
    float*         router_logits  = nullptr; // [max_T, 256]
    int32_t*       topk_ids       = nullptr; // [max_T, 8]
    float*         topk_weights   = nullptr; // [max_T, 8]
    int32_t*       exp_cnt        = nullptr; // [256]
    int32_t*       exp_off        = nullptr; // [257]
    int32_t*       exp_cur        = nullptr; // [256]
    int32_t*       active_exp     = nullptr; // [256] compacted active expert IDs
    int32_t*       num_active     = nullptr; // [1]   number of active experts
    int32_t*       sorted_tok     = nullptr; // [max_T * 8]
    float*         sorted_w       = nullptr; // [max_T * 8]
    int32_t*       pair_to_sorted = nullptr; // [max_T * 8] inverse map for zero-atomic gather combine!
    int32_t*       d_act_off      = nullptr; // [256] 16-padded activation row offsets for tcgen05 NVFP4
    int32_t*       d_sf_off       = nullptr; // [256] 128-padded scale-row offsets for tcgen05 NVFP4
    int32_t*       d_row_to_er    = nullptr; // [max_T * 8 + 256 * 16] compact (e<<16)|r map -> ZERO empty blocks!
    int32_t*       h_meta_pinned  = nullptr; // [768] pinned host: [0..255]=exp_cnt, [256..511]=act_off, [512..767]=sf_off
    int32_t*       h_row_to_er    = nullptr; // [max_T * 8 + 256 * 16] pinned host compact row map!
    __nv_bfloat16* inter          = nullptr; // [max_T * 8, 512] (BF16 or FP16 depending on path)
    __half*        x_f16          = nullptr; // [64, 2048] pre-converted clamped FP16 input for zero-SMEM MMA
    float*         out_f32        = nullptr; // [max_T, 2048]
    __nv_bfloat16* sh_gate        = nullptr; // [max_T, 512]
    __nv_bfloat16* sh_up          = nullptr; // [max_T, 512]
    __nv_bfloat16* sh_down        = nullptr; // [max_T, 2048]
    float*         sh_gate_s      = nullptr; // [max_T]
};

struct MoePrefillCombineSrc;

// Full MoE + Shared Expert forward:
//   x_in [T, 2048] -> out [T, 2048]
//   shared_big_ws: >= 128 MiB scratch (used when T >= 64 for Blackwell tcgen05 native NVFP4 MoE!)
void moe_forward(cublasHandle_t cublas,
                 const MoeWeights& w,
                 MoeWorkspace& ws,
                 const __nv_bfloat16* x_in,   // [T, 2048]
                 __nv_bfloat16* out,          // [T, 2048]
                 __nv_bfloat16* fp8_scratch,  // >= 52 MiB if FP8 && T > 8
                 void*          shared_big_ws,// >= 128 MiB if T >= 64
                 int T,
                 cudaStream_t stream,
                 bool defer_combine_m1 = false,
                 MoePrefillCombineSrc* defer_combine_prefill = nullptr);

// Unit-test helper: compare Blackwell tcgen05 NVFP4 Prefill vs legacy mma_f16 NVFP4 reference!
void moe_test_nvfp4_compare(const MoeWeights& w,
                            MoeWorkspace& ws,
                            const __nv_bfloat16* x_in,
                            float* out_ref_f32,
                            __nv_bfloat16* out_tc_bf16,
                            void* shared_big_ws,
                            int T,
                            cudaStream_t stream);

// Unit-test helper: compare zero-SMEM uint4 MMA MoE (T=1 and T=2..32) vs legacy mma_f16 reference!
void moe_test_small_compare(const MoeWeights& w,
                            MoeWorkspace& ws,
                            const __nv_bfloat16* x_in,
                            float* out_ref_f32,
                            __nv_bfloat16* out_fast_bf16,
                            int T,
                            cudaStream_t stream);

} // namespace pico
