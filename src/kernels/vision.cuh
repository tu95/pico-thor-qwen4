#pragma once
// Native Qwen4-VL Vision Encoder (27-layer ViT + 2x2 Spatial Merger -> 2048-dim LLM embeddings)
// Pure CUDA C++ / cuBLAS BF16 Tensor Core implementation, 100% lossless BF16, zero framework deps.

#include "../common.cuh"
#include "../weights.cuh"

namespace pico {

// Encode a single preprocessed image (or multi-frame visual clip) on GPU:
//   h_patches_bf16: host buffer of [N, 1536] BF16 (as uint16_t) in Qwen4 2x2 spatial-merge-block order,
//                   where N = grid_t * grid_h * grid_w (grid_h, grid_w even).
//   d_out_embeds:   device output buffer [N / 4, 2048] BF16.
//   shared_ws:      reusable scratchpad (e.g. engine ws_shared_big_ 128 MiB -> zero malloc for <= 6144 patches!).
// Returns true on success.
bool vision_encode_image(cublasHandle_t cublas,
                         const VisionWeights& w,
                         const uint16_t* h_patches_bf16,
                         int grid_t,
                         int grid_h,
                         int grid_w,
                         __nv_bfloat16* d_out_embeds,
                         void* shared_ws,
                         size_t shared_ws_bytes,
                         cudaStream_t stream);

// Scatter encoded image embeddings [img_num_tokens, 2048] into the overlapping span of
// ws_hyper [chunk_len, 4, 2048] (replicating across all 4 Hyper-Connection streams, matching embed_lookup_bf16).
void vision_scatter_to_hc4(const __nv_bfloat16* d_img_embeds,
                           __nv_bfloat16* ws_hyper,
                           int chunk_start,
                           int chunk_len,
                           int img_token_offset,
                           int img_num_tokens,
                           cudaStream_t stream);

// Built-in GPU vs CPU FP32 reference unit tests for all Vision Encoder kernels
// (pos_embed 2D bilinear interpolation, LayerNorm, 2D axial RoPE + QKV split, bidirectional FlashAttention, GELU, HC4 scatter).
bool vision_run_selftests(cudaStream_t stream);

} // namespace pico
