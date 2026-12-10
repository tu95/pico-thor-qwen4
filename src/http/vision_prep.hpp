#pragma once

#include "qwen4_chat.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pico_http {

constexpr int kVisionPatchSize = 16;
constexpr int kVisionTemporalPatchSize = 2;
constexpr int kVisionMergeSize = 2;
constexpr int kVisionFactor = kVisionPatchSize * kVisionMergeSize;  // 32
constexpr int kVisionPatchDim = 3 * kVisionTemporalPatchSize * kVisionPatchSize * kVisionPatchSize;  // 1536
constexpr int kVisionMinPixels = 65536;          // 256 x 256
constexpr int kVisionDefaultMaxPixels = 4194304; // 2048 x 2048
constexpr int kVisionHardMaxPixels = 16777216;   // 4096 x 4096
constexpr int kVisionLowDetailMaxPixels = 512 * 512;

class VisionInputError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct ProcessedImage {
    int32_t token_offset = 0;
    int32_t grid_t = 1;
    int32_t grid_h = 0;
    int32_t grid_w = 0;
    uint64_t content_hash = 0;
    // Length == grid_t * grid_h * grid_w * 1536 (little-endian BF16 values)
    std::vector<uint16_t> patches_bf16;

    int32_t num_patches() const { return grid_t * grid_h * grid_w; }
    int32_t num_merged_tokens() const {
        return grid_t * (grid_h / kVisionMergeSize) * (grid_w / kVisionMergeSize);
    }
};

// Exact Qwen2-VL / Qwen3-VL / Qwen4-VL smart_resize returning (h_bar, w_bar).
std::pair<int, int> smart_resize(int height, int width,
                                 int factor = kVisionFactor,
                                 int min_pixels = kVisionMinPixels,
                                 int max_pixels = 0);

// Decode, EXIF-orient, alpha-composite onto white, bicubic resize, and pack BF16 patches.
ProcessedImage preprocess_image_spec(const ojson& spec, int32_t token_offset = 0, int max_pixels = 0);

// Fast header-only token count estimator for /v1/messages/count_tokens & /v1/responses/input_tokens.
int32_t estimate_image_tokens(const ojson& spec, int max_pixels = 0);

// Direct raw-bytes helper (also useful for unit testing against Pillow).
ProcessedImage preprocess_image_bytes(const uint8_t* data, size_t len,
                                      int32_t token_offset = 0, int max_pixels = 0);

}  // namespace pico_http
