#pragma once
// Direct HuggingFace safetensors -> Thor GPU VRAM weight loader (ZERO weight conversion).

#include "common.cuh"
#include "safetensors.hpp"

#include <memory>
#include <string>
#include <vector>

namespace pico {

enum class DenseDType : uint8_t {
    BF16  = 0,
    FP8   = 1,
    NVFP4 = 2,
};

// A dense projection weight [N, K] row-major on GPU.
// In BF16 mode:  bf16 != nullptr.
// In FP8 mode:   fp8 != nullptr (F8_E4M3 [N, K]), row_scale != nullptr (F32 [N]).
// In NVFP4 mode: nvfp4_codes != nullptr (E2M1 [N, K/2]), nvfp4_scales != nullptr (linear UE4M3 [N, K/16]),
//                row_scale != nullptr (per-row F32 s2 [N]).
struct DenseMat {
    int N = 0;
    int K = 0;
    DenseDType dtype = DenseDType::BF16;
    __nv_bfloat16* bf16 = nullptr;
    uint8_t* fp8 = nullptr;
    float* row_scale = nullptr;
    uint8_t* nvfp4_codes = nullptr;
    uint8_t* nvfp4_scales = nullptr;
};

struct HC4Weights {
    __nv_bfloat16* hc_norm = nullptr;      // [8192]
    DenseMat down;                         // [256, 8192]
    DenseMat up;                           // [8192, 256]
    __nv_bfloat16* block_inject = nullptr; // [4, 8192] (nullptr on final hyper_connection_mixer)
};

struct GdnWeights {
    DenseMat in_proj_qkv;                  // [8192, 2048]
    DenseMat in_proj_z;                    // [4096, 2048]
    __nv_bfloat16* in_proj_a = nullptr;    // [32, 2048]
    __nv_bfloat16* in_proj_b = nullptr;    // [32, 2048]
    __nv_bfloat16* conv1d = nullptr;       // [8192, 4]
    float* A_log = nullptr;                // [32] F32
    float* dt_bias = nullptr;              // [32] F32
    __nv_bfloat16* norm = nullptr;         // [128] (plain RMSNormGated weight, NOT 1+w!)
    DenseMat out_proj;                     // [2048, 4096]
};

struct QsaWeights {
    DenseMat q_proj;                       // [8192, 2048] (16 heads * [Q(256), gate(256)])
    DenseMat k_proj;                       // [512, 2048]
    DenseMat v_proj;                       // [512, 2048]
    DenseMat o_proj;                       // [2048, 4096]
    __nv_bfloat16* q_norm = nullptr;       // [256] (1+w)
    __nv_bfloat16* k_norm = nullptr;       // [256] (1+w)
    DenseMat idx_qk_proj;                  // [640, 2048] ([4*128 Q, 1*128 K])
    __nv_bfloat16* idx_q_norm = nullptr;   // [128] (1+w)
    __nv_bfloat16* idx_k_norm = nullptr;   // [128] (1+w)
};

struct PleLayerWeights {
    DenseMat key_proj;                     // [8192, 2048]
    DenseMat value_proj;                   // [2048, 2048]
    __nv_bfloat16* norm_key = nullptr;     // [8192] (1+w, group=2048)
    __nv_bfloat16* norm_query = nullptr;   // [8192] (1+w, group=2048)
    __nv_bfloat16* norm_conv = nullptr;    // [8192] (1+w, group=2048)
    __nv_bfloat16* conv1d = nullptr;       // [8192, 4] (dilation=3)
};

// Blackwell sm_110a Native NVFP4 layout (ZERO extra VRAM vs raw HF, 128x4 swizzled scales!):
//   gate_up_codes:  [256, 1024, 1024] U8 (rows 0..511 gate, 512..1023 up -> fused tcgen05 GateUp!)
//   gate_up_scales: [256, 1024, 128]  U8 (UE4M3, 128x4 Blackwell swizzled)
//   down_codes:     [256, 2048, 256]  U8
//   down_scales:    [256, 2048, 32]   U8 (UE4M3, 128x4 Blackwell swizzled)
struct MoeWeights {
    __nv_bfloat16* router_gate = nullptr;        // [256, 2048]
    __nv_bfloat16* shared_expert_gate = nullptr; // [2048]
    DenseMat shared_gate;                        // [512, 2048]
    DenseMat shared_up;                          // [512, 2048]
    DenseMat shared_down;                        // [2048, 512]

    uint8_t* gate_up_codes  = nullptr; // [256, 1024, 1024]
    uint8_t* gate_up_scales = nullptr; // [256, 1024, 128] (128x4 swizzled!)
    uint8_t* down_codes     = nullptr; // [256, 2048, 256]
    uint8_t* down_scales    = nullptr; // [256, 2048, 32]  (128x4 swizzled!)
    float* gate_s2 = nullptr;                    // [256] F32 weight_scale_2
    float* up_s2   = nullptr;                    // [256] F32 weight_scale_2
    float* down_s2 = nullptr;                    // [256] F32 weight_scale_2
};

struct AblateSubspace {
    float* u0 = nullptr; // [2048] FP32 unit vector
    float* u1 = nullptr; // [2048] FP32 unit vector
    float  alpha0 = 0.0f;
    float  alpha1 = 0.0f;
};

struct LayerWeights {
    bool is_qsa = false;
    bool has_ple = false;
    bool has_ablate = false;
    HC4Weights attn_hc;
    HC4Weights mlp_hc;
    GdnWeights gdn;
    QsaWeights qsa;
    PleLayerWeights ple;
    MoeWeights moe;
    AblateSubspace ablate;
};

struct DFlash2LayerWeights {
    __nv_bfloat16* input_norm = nullptr;       // [2048] plain RMSNorm (NOT 1+w!)
    __nv_bfloat16* post_attn_norm = nullptr;   // [2048] plain RMSNorm
    __nv_bfloat16* attn_conv_base = nullptr;   // [2, 2, 2048]
    __nv_bfloat16* attn_conv_proj = nullptr;   // [512, 2048]
    __nv_bfloat16* mlp_conv_base = nullptr;    // [2, 2, 2048]
    __nv_bfloat16* mlp_conv_proj = nullptr;    // [512, 2048]
    DenseMat q_proj;                           // [2048, 2048]
    DenseMat k_proj;                           // [256, 2048]
    DenseMat v_proj;                           // [256, 2048]
    DenseMat o_proj;                           // [2048, 2048]
    __nv_bfloat16* q_norm = nullptr;           // [128] plain RMSNorm
    __nv_bfloat16* k_norm = nullptr;           // [128] plain RMSNorm
    DenseMat gate_proj;                        // [6144, 2048]
    DenseMat up_proj;                          // [6144, 2048]
    DenseMat down_proj;                        // [2048, 6144]
};

struct DFlash2Weights {
    bool loaded = false;
    DenseMat fc;                               // [2048, 10240] (BF16, FP8, or NVFP4)
    DenseMat lm_head_nvfp4;                    // optional shadow NVFP4 [248320, 2048] for drafter only!
    __nv_bfloat16* hidden_norm = nullptr;      // [2048] plain RMSNorm
    __nv_bfloat16* norm = nullptr;             // [2048] plain RMSNorm
    __nv_bfloat16* sel_hidden_proj = nullptr;  // [256, 2048]
    __nv_bfloat16* sel_pred_cb = nullptr;      // [248320, 256]
    __nv_bfloat16* sel_succ_cb = nullptr;      // [248320, 256]
    DFlash2LayerWeights layers[kDfLayers];
};

// Native Qwen4-VL Vision Encoder weights (333 BF16 tensors = 851.8 MiB, 100% lossless BF16!)
struct VisionBlockWeights {
    __nv_bfloat16* norm1_w = nullptr;          // [1152]
    __nv_bfloat16* norm1_b = nullptr;          // [1152]
    __nv_bfloat16* norm2_w = nullptr;          // [1152]
    __nv_bfloat16* norm2_b = nullptr;          // [1152]
    __nv_bfloat16* qkv_w   = nullptr;          // [3456, 1152]
    __nv_bfloat16* qkv_b   = nullptr;          // [3456]
    __nv_bfloat16* proj_w  = nullptr;          // [1152, 1152]
    __nv_bfloat16* proj_b  = nullptr;          // [1152]
    __nv_bfloat16* fc1_w   = nullptr;          // [4304, 1152]
    __nv_bfloat16* fc1_b   = nullptr;          // [4304]
    __nv_bfloat16* fc2_w   = nullptr;          // [1152, 4304]
    __nv_bfloat16* fc2_b   = nullptr;          // [1152]
};

struct VisionWeights {
    bool loaded = false;
    __nv_bfloat16* patch_proj_w = nullptr;     // [1152, 1536] (from [1152, 3, 2, 16, 16])
    __nv_bfloat16* patch_proj_b = nullptr;     // [1152]
    __nv_bfloat16* pos_embed    = nullptr;     // [2304, 1152] (48 x 48 learned grid)
    VisionBlockWeights blocks[kVisDepth];
    __nv_bfloat16* merger_norm_w = nullptr;    // [1152]
    __nv_bfloat16* merger_norm_b = nullptr;    // [1152]
    __nv_bfloat16* merger_fc1_w  = nullptr;    // [4608, 4608]
    __nv_bfloat16* merger_fc1_b  = nullptr;    // [4608]
    __nv_bfloat16* merger_fc2_w  = nullptr;    // [2048, 4608]
    __nv_bfloat16* merger_fc2_b  = nullptr;    // [2048]
};

// Owns all GPU weight slabs + PleDiskReader for Qwen4-35B-A3B-NVFP4 (+ optional DFlash2).
class ModelWeights {
public:
    ModelWeights() = default;
    ~ModelWeights();
    ModelWeights(const ModelWeights&) = delete;
    ModelWeights& operator=(const ModelWeights&) = delete;

    bool load(const std::string& target_dir,
              const std::string& dflash2_dir,
              const std::string& lora_dir,
              DenseDType dense_dtype,
              std::string& err,
              bool enable_vision = true);

    __nv_bfloat16* embed_tokens = nullptr; // [248320, 2048] BF16
    DenseMat lm_head;                      // [248320, 2048] BF16 or FP8
    HC4Weights final_hc;                   // hyper_connection_mixer (no inject)
    LayerWeights layers[kLayers];
    DFlash2Weights dflash2;
    VisionWeights vision;
    PleDiskReader ple_disk;
    int ablate_layers_loaded = 0;

    DenseDType dense_dtype() const { return dense_dtype_; }
    size_t vram_bytes() const { return vram_bytes_; }

private:
    void* alloc_gpu(size_t bytes);
    DenseDType dense_dtype_ = DenseDType::BF16;
    size_t vram_bytes_ = 0;
    std::vector<void*> allocs_;
};

} // namespace pico
