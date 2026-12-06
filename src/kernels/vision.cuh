#pragma once
// Pure CUDA C++ / PTX (sm_110a) Vision Encoder for Qwen4-35B-A3B (Qwen4MoeVisionModel):
//   - 27-layer ViT (hidden=1152, heads=16, head_dim=72, ff=4304, LayerNorm, gelu_pytorch_tanh)
//   - Bilinear pos_embed interpolation (48x48 -> grid_h x grid_w, align_corners=True, block-major)
//   - 2D Axial RoPE (head_dim=72, spatial_dim=36, theta=10000.0, FP32 NeoX rotate_half)
//   - Tensor Core mma_bf16_m16n8k16 FlashAttention-2 (bidirectional per-frame via cu_seqlens)
//   - 2x2 Spatial PatchMerger (pre-shuffle LayerNorm(1152) -> 4608 -> exact erf GELU -> 2048)

#include "../common.cuh"
#include "../weights.cuh"

#include <cstdint>
#include <vector>

namespace pico {

struct VisionImageInput {
    int grid_t = 1; // 1 for static images
    int grid_h = 0; // height / 16 (must be divisible by 2)
    int grid_w = 0; // width  / 16 (must be divisible by 2)
    uint64_t content_hash = 0;
    // Preprocessed patchified pixels in exact Qwen2VLImageProcessorFast block-major layout:
    // shape [grid_t * grid_h * grid_w, 1536] stored as raw BF16 uint16_t bits.
    std::vector<uint16_t> pixel_values_bf16;

    int num_patches() const { return grid_t * grid_h * grid_w; }
    int num_merged_tokens() const { return (grid_t * grid_h * grid_w) / (kVisMergeSize * kVisMergeSize); }
};

// Optional stage-by-stage debug outputs for --test-vision Golden numerical parity verification
struct VisionDebugOutputs {
    std::vector<float> after_patch_pos; // [N_patch, 1152] FP32
    std::vector<float> after_block0;    // [N_patch, 1152] FP32
    std::vector<float> merged_out;      // [N_merged, 2048] FP32
};

// Encode one or more images into contiguous [N_merged_total, 2048] BF16 embeddings on GPU.
// Allocates temporary scratch buffers sized to N_patch and frees them on completion (0 persistent VRAM).
bool vision_encode_images(cublasHandle_t cublas,
                          const VisionWeights& w,
                          const std::vector<VisionImageInput>& images,
                          GpuBuf& out_embeds_bf16,
                          cudaStream_t stream,
                          VisionDebugOutputs* debug_out = nullptr);

// Scatter encoded vision embeddings [N_merged, 2048] into HC4 hyper buffer [T, 4, 2048]
// for every token t in [0..T-1] where d_img_tok_idx[t] >= 0.
void vision_scatter_to_hc4(const __nv_bfloat16* d_vision_embeds, // [N_merged, 2048]
                           const int32_t* d_img_tok_idx,         // [T] (-1 for text, >=0 for image token index)
                           __nv_bfloat16* d_hyper,               // [T, 4, 2048]
                           int T,
                           cudaStream_t stream);

// Unit-test helper: compare Tensor Core mma_bf16 FlashAttention-2 vs exact FP32 reference for ViT (head_dim=72).
void vision_test_attn_compare(const __nv_bfloat16* d_q, // [S, 16, 72]
                              const __nv_bfloat16* d_k, // [S, 16, 72]
                              const __nv_bfloat16* d_v, // [S, 16, 72]
                              __nv_bfloat16* d_out_ref, // [S, 16, 72]
                              __nv_bfloat16* d_out_fast,// [S, 16, 72]
                              int S,
                              cudaStream_t stream);

} // namespace pico
