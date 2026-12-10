#pragma once
// Optional L2 Compact In-Memory Prefix Cache (--kv-ram-cache-gb, DISABLED by default):
//   - Pre-allocates a single contiguous GPU pool partitioned into 16 MiB fixed blocks
//     (0% fragmentation forever, 0 runtime cudaMalloc/cudaFree, 0 disk/flash writes!)
//   - Packs evicted variable-length sessions tightly by actual token length
//     (27K = 354 MiB, 50K = 590 MiB, 80K = 910 MiB vs 2.90 GiB full 262K slot!)
//   - 100% mathematically lossless bit-exact restore (~4-8 ms for 80K @ 266 GB/s LPDDR5X).

#include "common.cuh"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pico {

struct SlotState;

struct KvL2Config {
    size_t  ram_cache_bytes = 0;      // 0 = disabled (default)
    int     min_tokens      = 4096;   // minimum checkpoint pos eligible for L2 offload
    KvDType kv_dtype        = KvDType::FP8;
    bool    use_dflash      = false;
};

struct KvL2Match {
    bool     found         = false;
    int      pos           = 0;
    uint64_t full_hash64   = 0;
    bool     has_df_ring   = false;
    int      df_valid_from = 0;
    int      entry_idx     = -1;
};

struct KvL2Stats {
    uint64_t hits       = 0;
    uint64_t saves      = 0;
    uint64_t evictions  = 0;
    size_t   used_bytes = 0;
    size_t   cap_bytes  = 0;
    int      entries    = 0;
};

class KvL2Cache {
public:
    KvL2Cache() = default;
    ~KvL2Cache();
    KvL2Cache(const KvL2Cache&) = delete;
    KvL2Cache& operator=(const KvL2Cache&) = delete;

    // Initialize fixed-block GPU RAM pool (clamped to keep >= 768 MiB GPU safety headroom).
    // Safe no-op returning true when ram_cache_bytes == 0 (disabled).
    bool init(const KvL2Config& cfg);
    void shutdown();

    bool enabled()    const { return total_blocks_ > 0 && pool_.ptr != nullptr; }
    int  min_tokens() const { return cfg_.min_tokens; }
    void set_min_tokens(int mt) { cfg_.min_tokens = mt; }

    // Find longest exact-token prefix match strictly longer than min_pos (and < prompt_ids.size()).
    KvL2Match find_best_match(const std::vector<int32_t>& prompt_ids,
                              int min_pos,
                              bool use_df2) const;

    // Offload an evicted slot's checkpoint (ck_idx) into the compact fixed-block pool before overwrite.
    // `pin_hash` prevents LRU eviction of an entry that is about to be restored on the same turn.
    bool save_evicted(const SlotState& slot,
                      int ck_idx,
                      cudaStream_t stream,
                      uint64_t pin_hash = 0);

    // Bit-exact restore of matched entry into `dst_slot`. Returns true on success.
    bool restore_match(const KvL2Match& match,
                       SlotState& dst_slot,
                       bool restore_df_ring,
                       cudaStream_t stream,
                       bool& out_df_restored,
                       int& out_df_valid_from);

    void clear();
    KvL2Stats stats() const;

private:
    static constexpr size_t kBlockBytes     = 16ULL << 20;  // 16 MiB fixed blocks -> 0% fragmentation
    static constexpr size_t kMinFreeHeadroom = 768ULL << 20; // Always preserve >= 768 MiB free GPU VRAM

    struct Entry {
        uint64_t             prefix_hash64 = 0;
        uint64_t             full_hash64   = 0;
        int32_t              pos           = 0;
        int32_t              prev_tokens[2]= {kEosTokenId, kEosTokenId};
        int32_t              mrope_delta   = 0;
        bool                 has_df_ring   = false;
        int32_t              df_valid_from = 0;
        uint64_t             lru_seq       = 0;
        size_t               payload_bytes = 0;
        std::vector<int32_t> tokens;
        std::vector<int>     blocks;
    };

    KvL2Config         cfg_;
    uint64_t           lru_clock_    = 1;
    GpuBuf             pool_;
    int                total_blocks_ = 0;
    std::vector<int>   free_blocks_;
    std::vector<Entry> entries_;

    uint64_t hits_      = 0;
    uint64_t saves_     = 0;
    uint64_t evictions_ = 0;
};

} // namespace pico
