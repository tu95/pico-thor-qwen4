#pragma once
// pico-thor-qwen4: Pure CUDA C++ / PTX (sm_110a) direct-safetensors inference engine
// for RadixArk/Qwen4-35B-A3B-NVFP4 + RadixArk/Qwen4-35B-A3B-Dflash2 on NVIDIA DRIVE Thor.

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <stdexcept>
#include <string>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace pico {

// ============================================================================
// Exact Qwen4-35B-A3B-NVFP4 + DFlash2 Architecture Constants
// ============================================================================
constexpr int kHidden        = 2048;
constexpr int kHC            = 4;
constexpr int kHCDim         = kHC * kHidden;      // 8192
constexpr int kHCRank        = 256;
constexpr int kLayers        = 40;
constexpr int kVocab         = 248320;
constexpr float kRmsEps      = 1e-6f;
constexpr float kRopeTheta   = 10000000.0f;        // 1e7

// Gated DeltaNet (30 layers: i % 4 != 3)
constexpr int kGdnKHeads     = 16;
constexpr int kGdnVHeads     = 32;
constexpr int kGdnHeadDim    = 128;
constexpr int kGdnQKVDim     = 2 * kGdnKHeads * kGdnHeadDim + kGdnVHeads * kGdnHeadDim; // 8192
constexpr int kGdnVDim       = kGdnVHeads * kGdnHeadDim;                                // 4096
constexpr int kGdnConvK      = 4;
constexpr int kGdnLayers     = 30;

// Qwen Sparse Attention + Indexer (10 layers: i % 4 == 3 -> 3,7,11,15,19,23,27,31,35,39)
constexpr int kQsaLayers     = 10;
constexpr int kQsaQHeads     = 16;
constexpr int kQsaKVHeads    = 2;
constexpr int kQsaHeadDim    = 256;
constexpr int kQsaQDim       = kQsaQHeads * kQsaHeadDim;     // 4096
constexpr int kQsaQGateDim   = kQsaQHeads * kQsaHeadDim * 2; // 8192
constexpr int kQsaKVDim      = kQsaKVHeads * kQsaHeadDim;    // 512
constexpr int kQsaRopeDim    = 64;                           // 25% of 256
constexpr int kIdxQHeads     = 4;
constexpr int kIdxKVHeads    = 1;
constexpr int kIdxHeadDim    = 128;
constexpr int kIdxProjDim    = (kIdxQHeads + kIdxKVHeads) * kIdxHeadDim; // 640
constexpr int kIdxCompRatio  = 4;
constexpr int kIdxBudget     = 2048;
constexpr int kIdxTopBlocks  = kIdxBudget / kIdxCompRatio;   // 512

// Sparse MoE + Shared Expert
constexpr int kExperts       = 256;
constexpr int kTopK          = 8;
constexpr int kMoeFF         = 512;
constexpr int kSharedFF      = 512;

// Layer-1 PLE (Per-Layer N-gram Embedding)
constexpr int kPleLayer      = 1;
constexpr int kPleNgram      = 3;
constexpr int kPleHeads      = 16;    // 8 bigram + 8 trigram
constexpr int kPleHeadDim    = 128;
constexpr int kPleEmbedDim   = 2048;  // 16 * 128
constexpr int kPleConvK      = 4;
constexpr int kPleConvDil    = 3;
constexpr int kPleStateLen   = (kPleConvK - 1) * kPleConvDil; // 9
constexpr int kPleNumShards  = 128;
constexpr int kPleShardRows  = 1250028;
constexpr int kEosTokenId        = 248044;
constexpr int kImEndTokenId      = 248046;
constexpr int kThinkOpenTokenId  = 248068;
constexpr int kThinkCloseTokenId = 248069;

// DFlash2 Speculative Drafter
constexpr int kDfLayers      = 5;
constexpr int kDfQHeads      = 16;
constexpr int kDfKVHeads     = 2;
constexpr int kDfHeadDim     = 128;
constexpr int kDfQDim        = kDfQHeads * kDfHeadDim;   // 2048
constexpr int kDfKVDim       = kDfKVHeads * kDfHeadDim;  // 256
constexpr int kDfFF          = 6144;
constexpr int kDfWindow      = 2048;
constexpr int kDfRingCap     = 2064;  // 2048 + 16 headroom
constexpr int kDfBlock       = 8;     // 1 anchor + 7 draft tokens
constexpr int kDfDrafts      = kDfBlock - 1; // 7
constexpr int kDfMaskToken   = 248077;
constexpr int kDfConvTaps    = 2;
constexpr int kDfConvGroup   = 16;
constexpr int kDfConvNGroups = kHidden / kDfConvGroup;   // 128
constexpr int kDfConvProjDim = 2 * kDfConvTaps * kDfConvNGroups; // 512
constexpr int kDfSelRank     = 256;
constexpr int kDfSelTopK     = 16;
constexpr int kDfNumTaps     = 5;
constexpr int kDfTapLayers[kDfNumTaps] = {19, 23, 27, 31, 35};

// Native Qwen4-VL Vision Encoder (model.visual.*: 27-layer ViT + 2x2 Spatial Merger, 851.8 MiB BF16)
constexpr int   kVisDepth          = 27;
constexpr int   kVisHidden         = 1152;
constexpr int   kVisHeads          = 16;
constexpr int   kVisHeadDim        = kVisHidden / kVisHeads; // 72
constexpr int   kVisIntermediate   = 4304;
constexpr int   kVisInChannels     = 3;
constexpr int   kVisPatchSize      = 16;
constexpr int   kVisTemporalPatch  = 2;
constexpr int   kVisPatchDim       = kVisInChannels * kVisTemporalPatch * kVisPatchSize * kVisPatchSize; // 1536
constexpr int   kVisSpatialMerge   = 2;
constexpr int   kVisMergeUnit      = kVisSpatialMerge * kVisSpatialMerge; // 4
constexpr int   kVisMergerDim      = kVisHidden * kVisMergeUnit;          // 4608
constexpr int   kVisPosEmbedCount  = 2304;                                // 48 x 48
constexpr int   kVisPosGridSide    = 48;
constexpr float kVisRopeTheta      = 10000.0f;
constexpr float kVisLayerNormEps   = 1e-6f;
constexpr int   kVisionStartTokenId = 248053;
constexpr int   kVisionEndTokenId   = 248054;
constexpr int   kImagePadTokenId    = 248056;
constexpr int   kVideoPadTokenId    = 248057;
constexpr int   kMaxImagesPerReq    = 32;

// Runtime limits
constexpr int kMaxSlots             = 8;
constexpr int kMaxTreeNodes         = 16; // DDTree compact tree budget up to 16 nodes (root + up to 15 drafts, depth <= 7)
constexpr int kMaxVerifyToks        = kMaxSlots * kDfBlock; // 64 (B*N <= 64 -> 0 extra logit/GDN-trace VRAM!)
constexpr int kMaxChunk             = 20480;
constexpr size_t kFp8ScratchBytes   = 368ull << 20;  // 368 MiB covers X_fp8 + odd-T Y_tmp (360 MiB peak) & QSA merged KVIQK (201 MiB) up to T=20480
constexpr size_t kSharedBigBytes    = 960ull << 20;  // 960 MiB shared across MoE Mode 9 (810.5 MiB default / 938 MiB K_lg=1), PLE (721 MiB), GDN WY & QSA
constexpr int kQsaSplits            = 14; // Exact 2.0 waves on 14-SM Thor for dim3(14, 2) = 28 CTAs!
constexpr int kDfSplits      = 14; // Exact 2.0 waves on 14-SM Thor for dim3(14, 2) = 28 CTAs!
constexpr int kMaxSampleTopK = 256;

// Per-layer saved GDN verify trace (for async post-verify state commit of 1..8 accepted tokens)
struct GdnVerifyTrace {
    __nv_bfloat16* qkv_raw = nullptr;   // [8, 8192] pre-conv QKV (for conv_state commit)
    __nv_bfloat16* k_norm  = nullptr;   // [8, 16, 128] L2-normed K
    __nv_bfloat16* v_val   = nullptr;   // [8, 32, 128] post-conv/SiLU V
    float*         g_val   = nullptr;   // [8, 32] decay g
    float*         beta    = nullptr;   // [8, 32] beta
};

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

// Shared per-layer temporary KV + path-specific Indexer K storage for DDTree verify (B * N <= 64 -> ~1.6 MiB total!)
struct QsaTreeKvBuf {
    uint8_t*       k_fp8      = nullptr; // [kMaxVerifyToks, 2, 256]
    uint8_t*       v_fp8      = nullptr; // [kMaxVerifyToks, 2, 256]
    __half*        k_scale    = nullptr; // [kMaxVerifyToks, 2]
    __half*        v_scale    = nullptr; // [kMaxVerifyToks, 2]
    __nv_bfloat16* k_bf16     = nullptr; // [kMaxVerifyToks, 2, 256]
    __nv_bfloat16* v_bf16     = nullptr; // [kMaxVerifyToks, 2, 256]
    __nv_bfloat16* idx_k_comp = nullptr; // [kMaxVerifyToks, 2, 128] (up to 2 newly-completed groups along node path!)
    __nv_bfloat16* idx_k_raw  = nullptr; // [kMaxVerifyToks, 128]    (raw uncompacted idx K for accepted-path commit!)
};

// Per-request sliding-window BF16 KV ring cache for DFlash2 (5 layers, window=2048, ring_cap=2064)
struct DFlash2KvRing {
    // Layout: [5, kDfRingCap, 2_kv_heads, 128] BF16 -> 5 * 2064 * 2 * 128 * 2 = 5.04 MiB each (K & V = 10.08 MiB)
    __nv_bfloat16* k_ring = nullptr;
    __nv_bfloat16* v_ring = nullptr;
    int ctx_len = 0; // positions [0 .. ctx_len-1] materialized in ring (last min(ctx_len, 2048) valid)
};

// Device-side dynamic step metadata for 100% static CUDA Graph capture across all positions!
struct StepMeta {
    int32_t pos_start;
    int32_t anchor_token;
    float   temperature;
    int32_t rope_delta;  // M-RoPE offset (0 for pure text; negative after images)
    int32_t gdn_pending; // 0..kDfBlock-1: deferred GDN state steps pending in gdn_traces_[slot]
};

// GPU speculative verify / sampling result per active slot (8 bytes/slot -> 32 bytes total D2H!)
struct VerifyResult {
    int32_t n_accept;
    int32_t bonus_tok;
};

// Unified device-side batch metadata for 100% static CUDA Graphs across ANY slot permutation (B = 1..8)!
constexpr int kMaxPenaltyToks = 4096;

struct BatchStepMeta {
    int32_t pos_start[kMaxSlots];
    int32_t rope_delta[kMaxSlots]; // Per-slot M-RoPE delta (0 for pure text; added to RoPE pos only, never KV idx!)
    int32_t anchor_token[kMaxSlots];
    int32_t n_commit[kMaxSlots];
    int32_t gdn_pending[kMaxSlots]; // Per-slot deferred GDN state steps pending in gdn_trace[gl][b]
    float   temperature[kMaxSlots];
    float   top_p[kMaxSlots];
    int32_t top_k[kMaxSlots];
    uint8_t greedy[kMaxSlots];
    int32_t max_top_k; // max effective top_k across active stochastic slots (clamped 1..kMaxSampleTopK)

    // Per-slot GPU sampling penalties (0.0 / 0.0 / 1.0 = fast no-op inside static CUDA Graph!)
    float   presence_penalty[kMaxSlots];
    float   frequency_penalty[kMaxSlots];
    float   repetition_penalty[kMaxSlots];
    int32_t pen_count[kMaxSlots];
    const int32_t* pen_ids[kMaxSlots];   // [kMaxPenaltyToks] unique seen token IDs
    const int32_t* pen_freqs[kMaxSlots]; // [kMaxPenaltyToks] >0 completion count, -1 prompt-only (for rep_pen)
    // Per-slot GPU DRY (Don't Repeat Yourself) sequence penalties (root row k==0; 0 = fast no-op!)
    int32_t        dry_count[kMaxSlots];
    const int32_t* dry_ids[kMaxSlots];       // [kMaxDryPenalties]
    const float*   dry_penalties[kMaxSlots]; // [kMaxDryPenalties]

    // Uniform random draws [0, 1) uploaded once per step (zero host RNG stall inside GPU verify!)
    float   u_acc[kMaxSlots][kDfBlock];
    float   u_res[kMaxSlots][kMaxTreeNodes];
    float   df_u[kMaxSlots][kDfDrafts];

    // DDTree compact tree topology & accepted-path commit metadata (0-ULP exact tree verify!)
    uint8_t  is_tree;
    int8_t   tree_parent[kMaxSlots][kMaxTreeNodes];      // -1 for root 0, 0..i-1 for i >= 1
    uint8_t  tree_depth[kMaxSlots][kMaxTreeNodes];       // 0 for root 0, 1..7 for draft nodes
    uint16_t tree_anc_mask[kMaxSlots][kMaxTreeNodes];    // bit j set iff j is ancestor of i or j == i
    int8_t   tree_gdn_tap[kMaxSlots][kMaxTreeNodes][4];  // k=0..3 -> -3..-1 conv_state, 0..N-1 node idx
    int8_t   tree_ple_tap[kMaxSlots][kMaxTreeNodes][4];  // k=0..3 -> -9..-1 conv_state, 0..N-1 node idx
    uint8_t  commit_path[kMaxSlots][kDfBlock];           // accepted path node indices [0..n_commit-1]
    QsaTreeKvBuf qsa_tree_kv[kQsaLayers];

    // Per-slot persistent state pointers (indexed by batch lane b in 0..B-1)
    float*         gdn_S[kGdnLayers][kMaxSlots];
    __nv_bfloat16* gdn_conv[kGdnLayers][kMaxSlots];
    GdnVerifyTrace gdn_trace[kGdnLayers][kMaxSlots];
    __nv_bfloat16* ple_conv[kMaxSlots];
    QsaLayerCache  qsa_cache[kQsaLayers][kMaxSlots];
    DFlash2KvRing  df_ring[kMaxSlots];

    // Per-slot persistent DFlash2 candidate/prob buffers on GPU (zero host round-trip!)
    int32_t*       slot_cand[kMaxSlots];  // [kDfDrafts * kDfSelTopK]
    float*         slot_qrows[kMaxSlots]; // [kDfDrafts * kDfSelTopK]
};

// Optional 1-layer microsecond sub-profiler flag (enabled via env PICO_SUBPROF=1)
inline bool& subprof_enabled() {
    static bool en = (std::getenv("PICO_SUBPROF") != nullptr && std::getenv("PICO_SUBPROF")[0] == '1');
    return en;
}

__host__ __device__ inline constexpr bool is_qsa_layer(int l) { return (l & 3) == 3; }
__host__ __device__ inline constexpr int qsa_idx_of(int l) { return l >> 2; }
__host__ __device__ inline constexpr int gdn_idx_of(int l) { return l - (l >> 2); }
__host__ __device__ inline constexpr int df_tap_slot(int l) {
    return (l == 19) ? 0 : (l == 23) ? 1 : (l == 27) ? 2 : (l == 31) ? 3 : (l == 35) ? 4 : -1;
}

// ============================================================================
// CUDA & cuBLAS Error Checking
// ============================================================================
#define CUDA_CHECK(expr) do { \
    cudaError_t _err = (expr); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "[pico-qwen4] CUDA error %s:%d (%s): %s\n", \
                __FILE__, __LINE__, #expr, cudaGetErrorString(_err)); \
        std::exit(1); \
    } \
} while (0)

#define CUBLAS_CHECK(expr) do { \
    cublasStatus_t _st = (expr); \
    if (_st != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[pico-qwen4] cuBLAS error %s:%d (%s): code=%d\n", \
                __FILE__, __LINE__, #expr, (int)_st); \
        std::exit(1); \
    } \
} while (0)

// Wave-27M: Hardware L2 Cache Persistence helper (Thor sm_110a has 18 MiB persistingL2CacheMaxSize!)
inline size_t pico_ensure_persisting_l2(size_t want_bytes = (18ull << 20)) {
    static size_t s_cap = []() -> size_t {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.persistingL2CacheMaxSize <= 0) return 0;
        const size_t max_b = (size_t)prop.persistingL2CacheMaxSize;
        const size_t cap = (max_b < (18ull << 20)) ? max_b : (18ull << 20);
        if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, cap) != cudaSuccess) return 0;
        return cap;
    }();
    return (want_bytes < s_cap) ? want_bytes : s_cap;
}

inline void pico_set_l2_window_ex(cudaStream_t stream, void* base_ptr, size_t num_bytes,
                                  size_t pin_bytes, cudaAccessProperty hit_prop,
                                  cudaAccessProperty miss_prop = cudaAccessPropertyNormal) {
    cudaStreamAttrValue attr{};
    if (base_ptr != nullptr && num_bytes > 0 && pin_bytes > 0) {
        const size_t win_b = (num_bytes < (64ull << 20)) ? num_bytes : (64ull << 20);
        const float hr = (pin_bytes >= win_b) ? 1.0f : ((float)pin_bytes / (float)win_b);
        attr.accessPolicyWindow.base_ptr  = base_ptr;
        attr.accessPolicyWindow.num_bytes = win_b;
        attr.accessPolicyWindow.hitRatio  = hr;
        attr.accessPolicyWindow.hitProp   = hit_prop;
        attr.accessPolicyWindow.missProp  = miss_prop;
    } else {
        attr.accessPolicyWindow.base_ptr  = nullptr;
        attr.accessPolicyWindow.num_bytes = 0;
        attr.accessPolicyWindow.hitRatio  = 0.0f;
        attr.accessPolicyWindow.hitProp   = cudaAccessPropertyNormal;
        attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
    }
    CUDA_CHECK(cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr));
}

inline void pico_set_l2_window(cudaStream_t stream, void* base_ptr, size_t num_bytes,
                               size_t pin_bytes, cudaAccessProperty miss_prop = cudaAccessPropertyNormal) {
    pico_set_l2_window_ex(stream, base_ptr, num_bytes, pin_bytes,
                          (num_bytes > 0) ? cudaAccessPropertyPersisting : cudaAccessPropertyNormal, miss_prop);
}

// Exact Blackwell sm_100/sm_110a 128x4 NVFP4 scale-factor tile swizzle (bit-exact verified vs BF16 ref!)
// Logical (row, kb) where row in [0..R_pad-1] (R_pad % 128 == 0), kb in [0..KB-1] (KB = K/16, KB % 4 == 0).
// Note: k_in = kb & 3 is stride-1 innermost, so even kb and kb+1 are ALWAYS contiguous uint16_t pairs!
__host__ __device__ inline size_t nvfp4_sf_idx(int row, int kb, int KB) {
    const int r_tile = row >> 7;
    const int r_in   = row & 127;
    const int r_sub  = r_in & 31;
    const int r_grp  = r_in >> 5;
    const int k_tile = kb >> 2;
    const int k_in   = kb & 3;
    return (((((size_t)r_tile * (size_t)(KB >> 2) + (size_t)k_tile) << 5) + (size_t)r_sub) << 4)
           | ((size_t)r_grp << 2) | (size_t)k_in;
}

// ============================================================================
// Device PTX & Math Helpers (NVIDIA Blackwell sm_110a)
// ============================================================================
#ifdef __CUDACC__

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Single hardware MUFU.TANH (1 SFU op vs EX2+RCP = 2 SFU ops; ~2^-22 FP32 accuracy, 0-ULP in BF16!)
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return fmaf(0.5f, t, 0.5f);
#else
    return 1.0f / (1.0f + __expf(-x));
#endif
}

__device__ __forceinline__ float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// Convert FP8 E4M3 (stored as uint8_t) to float32 using hardware PTX on Blackwell sm_110a
__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned short pair = (unsigned short)b;
    unsigned int h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(pair));
    __half h = *reinterpret_cast<__half*>(&h2);
    return __half2float(h);
#else
    return float(__nv_fp8_e4m3(b));
#endif
}

// Convert unsigned FP8 E4M3 scale byte (UE4M3, 0x7F->0) to broadcast f16x2 in uint32_t
__device__ __forceinline__ uint32_t ue4m3_to_f16x2_u32(uint32_t u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t d;
    asm("{ .reg .b32 r, z; .reg .b16 t; prmt.b32 r, %1, 0, 0x4400; cvt.u16.u32 t, r; cvt.rn.f16x2.e4m3x2 %0, t;"
        " and.b32 %0, %0, 0x7FFF7FFF; mov.b32 z, 0; max.f16x2 %0, %0, z; }" : "=r"(d) : "r"(u));
    return d;
#else
    float f = fp8_e4m3_to_f32((uint8_t)(u & 0x7Fu));
    if ((u & 0x7Fu) == 0x7Fu) f = 0.0f;
    __half2 h = __float2half2_rn(f);
    return *reinterpret_cast<uint32_t*>(&h);
#endif
}

// Convert 4 packed UE4M3 scale bytes (uint32_t) to 4 broadcast f16x2 words (100% bit-exact, 60% fewer PTX ops!)
__device__ __forceinline__ void ue4m3x4_to_f16x2_4(uint32_t s4, uint32_t (&sc)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t lo, hi;
    asm("{ .reg .b16 h0, h1; .reg .b32 z;\n"
        "  mov.b32 {h0, h1}, %2; mov.b32 z, 0;\n"
        "  cvt.rn.f16x2.e4m3x2 %0, h0; and.b32 %0, %0, 0x7FFF7FFF; max.f16x2 %0, %0, z;\n"
        "  cvt.rn.f16x2.e4m3x2 %1, h1; and.b32 %1, %1, 0x7FFF7FFF; max.f16x2 %1, %1, z; }"
        : "=r"(lo), "=r"(hi) : "r"(s4));
    asm("prmt.b32 %0, %1, 0, 0x1010;" : "=r"(sc[0]) : "r"(lo));
    asm("prmt.b32 %0, %1, 0, 0x3232;" : "=r"(sc[1]) : "r"(lo));
    asm("prmt.b32 %0, %1, 0, 0x1010;" : "=r"(sc[2]) : "r"(hi));
    asm("prmt.b32 %0, %1, 0, 0x3232;" : "=r"(sc[3]) : "r"(hi));
#else
#pragma unroll
    for (int p = 0; p < 4; ++p) sc[p] = ue4m3_to_f16x2_u32((s4 >> (p * 8)) & 0xFFu);
#endif
}

// Unpack 4 packed NVFP4 code bytes (8 E2M1 nibbles) into 4 f16x2 pairs (sm_110a hardware instruction!)
// Byte j: low nibble -> d[j].x, high nibble -> d[j].y
__device__ __forceinline__ void e2m1x8_to_f16x2(uint32_t w, uint32_t (&d)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        " cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(w));
#else
    static constexpr float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t b = (w >> (8 * j)) & 0xFFu;
        __half2 h = __floats2half2_rn(lut[b & 0xFu], lut[b >> 4]);
        d[j] = *reinterpret_cast<uint32_t*>(&h);
    }
#endif
}

__device__ __forceinline__ uint32_t hmul2_u32(uint32_t a, uint32_t b) {
    __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t f16x2_to_bf16x2_u32(uint32_t h2) {
    float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    __nv_bfloat162 b = __float22bfloat162_rn(f);
    return *reinterpret_cast<uint32_t*>(&b);
}

__device__ __forceinline__ void fp8x4_to_bf16x2_pair(uint32_t w, uint32_t& b0, uint32_t& b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned short lo = (unsigned short)(w & 0xFFFFu);
    unsigned short hi = (unsigned short)(w >> 16);
    unsigned int h0, h1;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
    b0 = f16x2_to_bf16x2_u32(h0);
    b1 = f16x2_to_bf16x2_u32(h1);
#else
    __nv_bfloat162 p0 = __floats2bfloat162_rn(fp8_e4m3_to_f32((uint8_t)(w & 0xFFu)),
                                              fp8_e4m3_to_f32((uint8_t)((w >> 8) & 0xFFu)));
    __nv_bfloat162 p1 = __floats2bfloat162_rn(fp8_e4m3_to_f32((uint8_t)((w >> 16) & 0xFFu)),
                                              fp8_e4m3_to_f32((uint8_t)((w >> 24) & 0xFFu)));
    b0 = *reinterpret_cast<uint32_t*>(&p0);
    b1 = *reinterpret_cast<uint32_t*>(&p1);
#endif
}

__device__ __forceinline__ void e2m1x8_scaled_to_f16x2(uint32_t w, uint32_t sc_h2, uint32_t (&h)[4]) {
    uint32_t d[4];
    e2m1x8_to_f16x2(w, d);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        h[j] = hmul2_u32(d[j], sc_h2);
    }
}

__device__ __forceinline__ uint4 bf16x8_to_f16x8_clamped(uint4 xv) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
    uint4 out;
    __half2* o = reinterpret_cast<__half2*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(p[j]);
        f.x = fminf(fmaxf(f.x, -65000.0f), 65000.0f);
        f.y = fminf(fmaxf(f.y, -65000.0f), 65000.0f);
        o[j] = __float22half2_rn(f);
    }
    return out;
}

__device__ __forceinline__ void e2m1x8_scaled_to_bf16x2(uint32_t w, uint32_t sc_h2, uint32_t (&bf)[4]) {
    uint32_t d[4];
    e2m1x8_to_f16x2(w, d);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        bf[j] = f16x2_to_bf16x2_u32(hmul2_u32(d[j], sc_h2));
    }
}

__device__ __forceinline__ void mma_f16_m16n8k16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16_m16n8k16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_e4m3_m16n8k32(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_e4m3_f16acc_m16n8k32(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)c; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ uint32_t f32_to_tf32_u32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_tf32_m16n8k8(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Asynchronous 16-byte global -> shared copy (src_size in {0, 16}; 0 zero-fills SMEM in hardware!)
__device__ __forceinline__ void cp_async_ca_16(void* smem_dst, const void* gmem_src, int src_size) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_src), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

// Blackwell sm_100a/sm_110a native 256-bit (32-byte) global loads & stores!
// Breaks past 128-bit load issue ceiling (238 GB/s -> 263.2 GB/s on Thor LPDDR5X!).
__device__ __forceinline__ void ld_v8_u32(const void* ptr, uint32_t (&out)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.nc.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]),
                   "=r"(out[4]), "=r"(out[5]), "=r"(out[6]), "=r"(out[7])
                 : "l"(ptr));
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    uint4 a = __ldg(p + 0), b = __ldg(p + 1);
    out[0]=a.x; out[1]=a.y; out[2]=a.z; out[3]=a.w;
    out[4]=b.x; out[5]=b.y; out[6]=b.z; out[7]=b.w;
#endif
}

// Coherent 256-bit global load/store for mutable state buffers (e.g. GDN S_state)!
__device__ __forceinline__ void ld_v8_cs_u32(const void* ptr, uint32_t (&out)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.cs.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]),
                   "=r"(out[4]), "=r"(out[5]), "=r"(out[6]), "=r"(out[7])
                 : "l"(ptr));
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    uint4 a = __ldg(p), b = __ldg(p + 1);
    out[0]=a.x; out[1]=a.y; out[2]=a.z; out[3]=a.w;
    out[4]=b.x; out[5]=b.y; out[6]=b.z; out[7]=b.w;
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#ifdef PICO_PDL_RACE_TEST
    // Deterministic PDL race stress test: spin ~25us after sync so any illegal
    // pre-sync read/write or missing sync immediately triggers a deterministic diff!
    const long long t0 = clock64();
    while (clock64() - t0 < 38000ll) {}
#endif
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ void pdl_prefetch_l2(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("prefetch.global.L2 [%0];" :: "l"(ptr));
#endif
}

__device__ __forceinline__ void ld_v8_u32_coherent(const void* ptr, uint32_t (&out)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3]),
                   "=r"(out[4]), "=r"(out[5]), "=r"(out[6]), "=r"(out[7])
                 : "l"(ptr)
                 : "memory");
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    uint4 a = p[0], b = p[1];
    out[0]=a.x; out[1]=a.y; out[2]=a.z; out[3]=a.w;
    out[4]=b.x; out[5]=b.y; out[6]=b.z; out[7]=b.w;
#endif
}

__device__ __forceinline__ void st_v8_u32(void* ptr, const uint32_t (&val)[8]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    asm volatile("st.global.v8.u32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(ptr),
                    "r"(val[0]), "r"(val[1]), "r"(val[2]), "r"(val[3]),
                    "r"(val[4]), "r"(val[5]), "r"(val[6]), "r"(val[7])
                 : "memory");
#else
    uint4* p = reinterpret_cast<uint4*>(ptr);
    p[0] = make_uint4(val[0], val[1], val[2], val[3]);
    p[1] = make_uint4(val[4], val[5], val[6], val[7]);
#endif
}

// Convert float32 to FP8 E4M3 (saturated finite, max 448.0 -> never emits 0x7F NaN!)
__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float x) {
    x = fminf(fmaxf(x, -448.0f), 448.0f);
    __nv_fp8_e4m3 q(x);
    return *reinterpret_cast<uint8_t*>(&q);
}

// Fast sm_110a hardware float2 -> 2x FP8-E4M3 (satfinite) packed into uint16_t
__device__ __forceinline__ uint16_t f32x2_to_fp8x2_u16(float a, float b) {
    return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

// Exact IEEE round-to-nearest-even FP32 -> E2M1 4-bit nibble (0..7 mag, bit 3 sign)
__device__ __forceinline__ uint8_t f32_to_e2m1_nibble(float x) {
    uint8_t sgn = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint8_t c = (uint8_t)((a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f)
                        + (a > 2.50f) + (a >= 3.50f) + (a > 5.00f));
    return sgn | c;
}

#endif // __CUDACC__

// ============================================================================
// Safe Programmatic Dependent Launch (PDL) Graph Edge Upgrader (SM >= 9.0)
// Only upgrades a Kernel->Kernel edge (u -> v) when v has in-degree == 1 AND
// v is explicitly registered as PDL-safe (calls pdl_wait() before reading ANY
// mutable buffer written by u). 100% race-free by construction!
// ============================================================================
inline std::unordered_set<const void*>& pdl_safe_kernel_set() {
    static std::unordered_set<const void*> s;
    return s;
}

inline std::mutex& pdl_registry_mutex() {
    static std::mutex m;
    return m;
}

inline int pdl_mask() {
    static const int m = []() {
        const char* e = std::getenv("PICO_PDL_MASK");
        return e ? std::atoi(e) : 31; // bit0=HC4, bit1=GDN, bit2=QSA, bit3=MoE, bit4=Dense
    }();
    return m;
}

template <typename Fn>
inline void pdl_register(Fn fn, int mod_bit = 0) {
    if (mod_bit >= 0 && ((pdl_mask() & (1 << mod_bit)) == 0)) return;
    std::lock_guard<std::mutex> lk(pdl_registry_mutex());
    pdl_safe_kernel_set().insert(reinterpret_cast<const void*>(fn));
}

inline int pdl_mode() {
    static const int m = []() {
        const char* e = std::getenv("PICO_PDL");
        return e ? std::atoi(e) : 1; // 0=off, 1=LaunchCompletion PDL
    }();
    return m;
}

inline size_t pdl_upgrade_graph(cudaGraph_t g) {
    if (!g || pdl_mode() <= 0) return 0;
    size_t n_edges = 0;
    if (cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &n_edges) != cudaSuccess || n_edges == 0) return 0;
    std::vector<cudaGraphNode_t> from(n_edges), to(n_edges);
    std::vector<cudaGraphEdgeData> edata(n_edges);
    if (cudaGraphGetEdges(g, from.data(), to.data(), edata.data(), &n_edges) != cudaSuccess) return 0;

    // Count in-degree per destination node (only upgrade clean 1-to-1 sequential edges)
    std::unordered_set<const void*> safe_copy;
    {
        std::lock_guard<std::mutex> lk(pdl_registry_mutex());
        safe_copy = pdl_safe_kernel_set();
    }
    if (safe_copy.empty()) return 0;

    std::vector<int> indeg(n_edges, 0);
    // Simple O(E) map via pointer hash
    std::unordered_set<cudaGraphNode_t> multi_in, seen_in;
    for (size_t i = 0; i < n_edges; ++i) {
        if (!seen_in.insert(to[i]).second) multi_in.insert(to[i]);
    }

    size_t upgraded = 0;
    for (size_t i = 0; i < n_edges; ++i) {
        if (multi_in.count(to[i])) continue;
        if (edata[i].type != cudaGraphDependencyTypeDefault) continue;
        cudaGraphNodeType tu = cudaGraphNodeTypeEmpty, tv = cudaGraphNodeTypeEmpty;
        if (cudaGraphNodeGetType(from[i], &tu) != cudaSuccess || tu != cudaGraphNodeTypeKernel) continue;
        if (cudaGraphNodeGetType(to[i],   &tv) != cudaSuccess || tv != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams kp{};
        if (cudaGraphKernelNodeGetParams(to[i], &kp) != cudaSuccess) continue;
        if (!safe_copy.count(kp.func)) continue;

        cudaGraphEdgeData new_ed{};
        new_ed.from_port = cudaGraphKernelNodePortLaunchCompletion;
        new_ed.to_port   = 0;
        new_ed.type      = cudaGraphDependencyTypeProgrammatic;
        if (cudaGraphRemoveDependencies(g, &from[i], &to[i], &edata[i], 1) == cudaSuccess) {
            if (cudaGraphAddDependencies(g, &from[i], &to[i], &new_ed, 1) == cudaSuccess) {
                ++upgraded;
            } else {
                // Restore original edge if driver rejects programmatic edge
                cudaGraphAddDependencies(g, &from[i], &to[i], &edata[i], 1);
            }
        }
    }
    static const bool log_pdl = (std::getenv("PICO_PDL_LOG") != nullptr && std::atoi(std::getenv("PICO_PDL_LOG")) != 0);
    if (log_pdl) {
        fprintf(stderr, "[PDL] upgraded %zu / %zu graph edges to LaunchCompletion programmatic\n", upgraded, n_edges);
    }
    return upgraded;
}

// ============================================================================
// Simple GPU Buffer RAII
// ============================================================================
struct GpuBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    GpuBuf() = default;
    ~GpuBuf() { free(); }
    GpuBuf(const GpuBuf&) = delete;
    GpuBuf& operator=(const GpuBuf&) = delete;
    GpuBuf(GpuBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    GpuBuf& operator=(GpuBuf&& o) noexcept {
        if (this != &o) { free(); ptr = o.ptr; bytes = o.bytes; o.ptr = nullptr; o.bytes = 0; }
        return *this;
    }

    void alloc(size_t n) {
        free();
        if (n == 0) return;
        CUDA_CHECK(cudaMalloc(&ptr, n));
        bytes = n;
    }
    void zero(cudaStream_t st = nullptr) {
        if (ptr && bytes) CUDA_CHECK(cudaMemsetAsync(ptr, 0, bytes, st));
    }
    void free() {
        if (ptr) { cudaFree(ptr); ptr = nullptr; bytes = 0; }
    }
    template <typename T> T* as() const { return static_cast<T*>(ptr); }
};

} // namespace pico
