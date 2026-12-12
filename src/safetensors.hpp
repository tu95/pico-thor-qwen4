#pragma once
// Zero-dependency sharded HuggingFace safetensors reader + direct O_DIRECT PLE n-gram disk reader.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace pico {

enum class DType : uint8_t {
    Unknown = 0,
    F32,
    BF16,
    F16,
    F8_E4M3,
    U8,
    I64,
    I32,
};

struct TensorEntry {
    std::string name;
    int file_idx = -1;          // index into SafetensorsRepo::files
    uint64_t file_offset = 0;   // absolute byte offset inside shard file (8 + hdr_len + data_offsets[0])
    uint64_t nbytes = 0;
    DType dtype = DType::Unknown;
    std::vector<int64_t> shape;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

class SafetensorsRepo {
public:
    // Opens either a sharded directory (model.safetensors.index.json) or a single model.safetensors file/dir.
    bool open(const std::string& path, std::string& err);

    const TensorEntry* find(const std::string& name) const;
    const TensorEntry& require(const std::string& name) const;

    // Reads raw tensor bytes directly from disk into dst (exact nbytes).
    bool read_tensor_raw(const TensorEntry& t, void* dst, std::string& err) const;

    // Reads tensor and converts to float32 (supports F32, BF16, F16).
    bool read_tensor_f32(const TensorEntry& t, std::vector<float>& out, std::string& err) const;

    // Reads I64 tensor.
    bool read_tensor_i64(const TensorEntry& t, std::vector<int64_t>& out, std::string& err) const;

    const std::vector<std::string>& files() const { return files_; }
    const std::unordered_map<std::string, TensorEntry>& tensors() const { return tensors_; }

private:
    bool parse_shard_header(int file_idx, const std::string& full_path, std::string& err);
    std::vector<std::string> files_;
    std::unordered_map<std::string, TensorEntry> tensors_;
};

// Direct-from-safetensors PLE n-gram reader (shards 0..127 across shards 1..5).
// Uses O_DIRECT (on Linux) / F_NOCACHE (on macOS) so reading 19 GiB of PLE embeddings
// consumes ~0 host page cache and 0 GPU VRAM!
class PleDiskReader {
public:
    PleDiskReader() = default;
    ~PleDiskReader();
    PleDiskReader(const PleDiskReader&) = delete;
    PleDiskReader& operator=(const PleDiskReader&) = delete;

    bool init(const SafetensorsRepo& repo, std::string& err);

    // Given sequence token history:
    //   prev_tokens[0..1]: the 2 tokens immediately preceding input_ids[0] (EOS=248044 before seq start)
    //   input_ids[0..T-1]: current tokens to look up
    // Writes [T, 2048] BF16 (as uint16_t) into out_bf16 (host buffer of size T * 2048).
    // Thread-safe & OpenMP-parallelized for prefill chunks!
    void lookup_bf16(const int32_t prev_tokens[2],
                     const int32_t* input_ids,
                     int T,
                     uint16_t* out_bf16) const;

    // Batched multi-slot PLE lookup: combines all B * blk * 16 rows into ONE deduplicated,
    // LBA-sorted OpenMP pass across all B slots (eliminates B serial OpenMP spawns + duplicate NVMe reads!).
    void lookup_bf16_batch(int B,
                           const int32_t prev_tokens[][2],
                           const int32_t* input_ids_flat,
                           int blk,
                           uint16_t* out_bf16_flat) const;

    // Tree-aware batched multi-slot PLE lookup for DDTree verify (exact parent-chain bigram/trigram hashes!).
    void lookup_bf16_tree_batch(int B,
                                const int32_t prev_tokens[][2],
                                const int32_t* tree_tokens_flat,
                                const int8_t tree_parents[][16],
                                int tree_N,
                                uint16_t* out_bf16_flat) const;

    // Pre-warm the 2-way PLE cache for B root tokens (e.g. overlapped on CPU while GPU runs DFlash2 draft!).
    // 100% read-only & thread-safe; eliminates ~25% of TREE_PLE disk misses on Step t+1 for 0.00ms GPU cost!
    void warm_cache_roots(int B,
                          const int32_t prev_tokens[][2],
                          const int32_t* root_tokens) const;

    // Variable-length packed mixed decode+prefill PLE lookup: resolves all slices with out_bf16 != nullptr
    // in ONE deduplicated LBA-sorted page-coalesced NVMe pass (skips preloaded slices cleanly).
    struct VarlenSlice {
        int32_t        prev_tokens[2] = {0, 0};
        const int32_t* input_ids      = nullptr; // [len]
        const int8_t*  tree_parents   = nullptr; // [len] if DDTree decode slice, else nullptr
        int            len            = 0;
        uint16_t*      out_bf16       = nullptr; // [len * 2048] (nullptr -> skip)
    };
    void lookup_bf16_varlen(const VarlenSlice* slices, int n_slices) const;

    // Helper: compute the 16 global n-gram row indices for token t (exposed for unit testing).
    void compute_ngram_rows(const int32_t prev_tokens[2],
                            const int32_t* input_ids,
                            int T,
                            int64_t* out_rows_16) const;

    void compute_ngram_rows_tree(const int32_t prev_tokens[2],
                                 const int32_t* tree_tokens,
                                 const int8_t* tree_parents,
                                 int tree_N,
                                 int64_t* out_rows_16) const;

    float weight_scale() const { return weight_scale_; }
    int64_t shard_rows() const { return shard_rows_; }
    size_t cache_bytes() const { return cache_data_.size(); }

private:
    struct ShardLoc {
        int fd_idx = -1;
        uint64_t file_offset = 0; // byte offset of shard_i.weight[0,0] in its safetensors file
    };

    bool cache_has(int64_t global_row) const;
    bool cache_probe(int64_t global_row, uint8_t out_fp8[128]) const;
    void cache_insert(int64_t global_row, const uint8_t fp8[128], bool is_demand) const;
    void backfill_page_to_cache(int64_t shard_id, uint64_t aligned_off, size_t valid_len,
                                const uint8_t* bounce, int64_t demand_row) const;
    void run_io_parallel(int n_tasks, int max_threads, const std::function<void()>& worker_fn) const;

    struct IoPool;
    mutable IoPool* io_pool_ = nullptr;

    std::vector<int> fds_;
    std::vector<bool> fd_direct_;
    ShardLoc shards_[128];
    int64_t multipliers_[3] = {0, 0, 0};
    int64_t head_vocab_sizes_[16] = {};
    int64_t head_offsets_[16] = {};
    int64_t shard_rows_ = 1250028;
    int32_t eos_token_id_ = 248044;
    float weight_scale_ = 1.0f;
    uint16_t fp8_to_bf16_lut_[256] = {};

    // Configurable 2-way set-associative userspace FP8 row cache (default 2048 MiB via PICO_PLE_CACHE_MB;
    // zero OS page cache bloat + 4 KiB full-page 32-row non-polluting neighbor backfill!)
    static constexpr size_t kCacheWays    = 2;
    static constexpr size_t kCacheStripes = 1024;
    size_t cache_sets_ = 0;               // power of 2 (0 = disabled)
    mutable std::vector<int64_t> cache_tags_;   // [cache_sets_ * 2]
    mutable std::vector<uint8_t> cache_lru_;    // [cache_sets_] (0 or 1 = MRU way)
    mutable std::vector<uint8_t> cache_data_;   // [cache_sets_ * 2 * 128]
    mutable std::atomic_flag cache_locks_[kCacheStripes] = {};
};

} // namespace pico
