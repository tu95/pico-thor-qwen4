#include "kv_l2_cache.cuh"
#include "engine.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace pico {

namespace {

inline uint64_t hash_tokens_64(const int32_t* ids, int n) {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ ((uint64_t)n * 0xbf58476d1ce4e5b9ull);
    for (int i = 0; i < n; ++i) {
        uint64_t v = (uint64_t)(uint32_t)ids[i] + 0x9e3779b97f4a7c15ull;
        v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
        v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    }
    return h;
}

struct TensorSeg {
    void*  ptr   = nullptr; // nullptr on restore means advance offset (skip optional df_ring)
    size_t bytes = 0;
};

// Build exact ordered list of GPU tensor segments representing a complete lossless checkpoint at `pos`.
// If `ck != nullptr`, builds source segments for SAVE (checkpoint buffers + slot QSA KV[0..pos)).
// If `ck == nullptr`, builds destination segments for RESTORE into `slot`.
size_t build_checkpoint_segments(const SlotState& slot,
                                 const PrefixCheckpoint* ck,
                                 int pos,
                                 KvDType kv_dtype,
                                 bool include_df_ring,
                                 bool copy_df_ring,
                                 std::vector<TensorSeg>& segs) {
    segs.clear();
    segs.reserve(4 + kQsaLayers * 6 + 2);
    auto add = [&](void* p, size_t b) {
        if (b > 0) segs.push_back({p, b});
    };

    const size_t tail_bytes = (size_t)4 * kIdxHeadDim * sizeof(__nv_bfloat16);
    if (ck != nullptr) {
        add(ck->gdn_S.ptr,    slot.gdn_S.bytes);
        add(ck->gdn_conv.ptr, slot.gdn_conv.bytes);
        add(ck->ple_conv.ptr, slot.ple_conv.bytes);
        uint8_t* tail_base = ck->qsa_idx_tail.as<uint8_t>();
        for (int qi = 0; qi < kQsaLayers; ++qi) {
            add(tail_base + (size_t)qi * tail_bytes, tail_bytes);
        }
        if (include_df_ring) {
            add(ck->df_k_ring.ptr, slot.df_k_ring.bytes);
            add(ck->df_v_ring.ptr, slot.df_v_ring.bytes);
        }
    } else {
        add(slot.gdn_S.ptr,    slot.gdn_S.bytes);
        add(slot.gdn_conv.ptr, slot.gdn_conv.bytes);
        add(slot.ple_conv.ptr, slot.ple_conv.bytes);
        for (int qi = 0; qi < kQsaLayers; ++qi) {
            add(slot.qsa_cache[qi].idx_k_tail, tail_bytes);
        }
        if (include_df_ring) {
            add(copy_df_ring ? slot.df_k_ring.ptr : nullptr, slot.df_k_ring.bytes);
            add(copy_df_ring ? slot.df_v_ring.ptr : nullptr, slot.df_v_ring.bytes);
        }
    }

    const int n_comp = pos >> 2;
    for (int qi = 0; qi < kQsaLayers; ++qi) {
        const QsaLayerCache& qc = slot.qsa_cache[qi];
        if (kv_dtype == KvDType::FP8) {
            const size_t kv_bytes = (size_t)pos * kQsaKVDim;
            const size_t sc_bytes = (size_t)pos * kQsaKVHeads * sizeof(__half);
            add(qc.k_fp8,   kv_bytes);
            add(qc.v_fp8,   kv_bytes);
            add(qc.k_scale, sc_bytes);
            add(qc.v_scale, sc_bytes);
        } else {
            const size_t kv_bytes = (size_t)pos * kQsaKVDim * sizeof(__nv_bfloat16);
            add(qc.k_bf16, kv_bytes);
            add(qc.v_bf16, kv_bytes);
        }
        if (n_comp > 0) {
            add(qc.idx_k_comp, (size_t)n_comp * kIdxHeadDim * sizeof(__nv_bfloat16));
        }
    }

    size_t total = 0;
    for (const auto& s : segs) total += s.bytes;
    return total;
}

} // namespace

KvL2Cache::~KvL2Cache() {
    shutdown();
}

bool KvL2Cache::init(const KvL2Config& cfg) {
    shutdown();
    cfg_ = cfg;
    if (cfg_.ram_cache_bytes == 0) return true;

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const size_t avail_safe = (free_b > kMinFreeHeadroom) ? (free_b - kMinFreeHeadroom) : 0;
    const size_t want_bytes = std::min(cfg_.ram_cache_bytes, avail_safe);
    const int n_blocks = (int)(want_bytes / kBlockBytes);
    if (n_blocks <= 0) {
        fprintf(stderr, "[init] WARNING: L2 RAM Prefix Cache requested %.2f GiB, but only %.2f GiB GPU VRAM free (need >= %.2f GiB headroom); disabled.\n",
                (double)cfg_.ram_cache_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)free_b / (1024.0 * 1024.0 * 1024.0),
                (double)kMinFreeHeadroom / (1024.0 * 1024.0 * 1024.0));
        return true;
    }

    const size_t alloc_bytes = (size_t)n_blocks * kBlockBytes;
    if (want_bytes < cfg_.ram_cache_bytes) {
        fprintf(stderr, "[init] L2 RAM Prefix Cache clamped %.2f GiB -> %.2f GiB to preserve >= 768 MiB GPU VRAM headroom.\n",
                (double)cfg_.ram_cache_bytes / (1024.0 * 1024.0 * 1024.0),
                (double)alloc_bytes / (1024.0 * 1024.0 * 1024.0));
    }

    pool_.alloc(alloc_bytes);
    total_blocks_ = n_blocks;
    free_blocks_.reserve(n_blocks);
    for (int i = n_blocks - 1; i >= 0; --i) {
        free_blocks_.push_back(i);
    }
    fprintf(stderr, "[init] L2 Compact RAM Prefix Cache enabled: %.2f GiB (%d x 16 MiB fixed blocks, min_tokens=%d, 0 disk writes)\n",
            (double)alloc_bytes / (1024.0 * 1024.0 * 1024.0), total_blocks_, cfg_.min_tokens);
    return true;
}

void KvL2Cache::shutdown() {
    entries_.clear();
    free_blocks_.clear();
    total_blocks_ = 0;
    pool_.free();
}

void KvL2Cache::clear() {
    if (!enabled()) return;
    entries_.clear();
    free_blocks_.clear();
    free_blocks_.reserve(total_blocks_);
    for (int i = total_blocks_ - 1; i >= 0; --i) {
        free_blocks_.push_back(i);
    }
}

KvL2Match KvL2Cache::find_best_match(const std::vector<int32_t>& prompt_ids,
                                     int min_pos,
                                     bool use_df2) const {
    KvL2Match best{};
    if (!enabled() || entries_.empty()) return best;

    const int L = (int)prompt_ids.size();
    if (L <= 1) return best;

    const int pfx_len_4k = std::min(L, 4096);
    const uint64_t pfx_h4k = hash_tokens_64(prompt_ids.data(), pfx_len_4k);

    uint64_t best_lru = 0;
    for (int i = 0; i < (int)entries_.size(); ++i) {
        const Entry& e = entries_[i];
        if (e.pos <= min_pos || e.pos >= L) continue;
        if (e.pos < best.pos) continue;
        if (e.pos == best.pos && e.lru_seq <= best_lru) continue;
        if (use_df2 && !e.has_df_ring && (L - e.pos) < kDfWindow) continue;

        // Fast prefix hash check before full exact token comparison
        const uint64_t want_pfx = (e.pos >= 4096) ? pfx_h4k : hash_tokens_64(prompt_ids.data(), e.pos);
        if (e.prefix_hash64 != want_pfx) continue;
        if ((int)e.tokens.size() != e.pos) continue;
        if (std::memcmp(e.tokens.data(), prompt_ids.data(), (size_t)e.pos * sizeof(int32_t)) != 0) continue;

        best.found         = true;
        best.pos           = e.pos;
        best.full_hash64   = e.full_hash64;
        best.has_df_ring   = e.has_df_ring;
        best.df_valid_from = e.df_valid_from;
        best.entry_idx     = i;
        best_lru           = e.lru_seq;
    }
    return best;
}

bool KvL2Cache::save_evicted(const SlotState& slot,
                             int ck_idx,
                             cudaStream_t stream,
                             uint64_t pin_hash) {
    if (!enabled() || ck_idx < 0 || ck_idx >= kSlotTotalCkpts) return false;
    const PrefixCheckpoint& ck = slot.ckpts[ck_idx];
    const int pos = ck.pos;
    if (pos < cfg_.min_tokens || !slot.cached_images.empty() || (int)slot.cached_tokens.size() < pos) {
        return false;
    }

    const uint64_t prefix_h = hash_tokens_64(slot.cached_tokens.data(), std::min(pos, 4096));
    const uint64_t full_h   = hash_tokens_64(slot.cached_tokens.data(), pos);
    const bool save_df_ring = cfg_.use_dflash && ck.has_df_ring && ck.df_ring_populated &&
                              ck.df_k_ring.ptr != nullptr && ck.df_v_ring.ptr != nullptr;

    // Deduplicate: if exact same (full_hash64, pos, tokens) already cached (with equal or better df_ring), refresh LRU!
    for (auto& e : entries_) {
        if (e.full_hash64 == full_h && e.pos == pos &&
            (int)e.tokens.size() == pos &&
            std::memcmp(e.tokens.data(), slot.cached_tokens.data(), (size_t)pos * sizeof(int32_t)) == 0) {
            if (e.has_df_ring || !save_df_ring) {
                e.lru_seq = ++lru_clock_;
                return true;
            }
            // Existing entry lacked df_ring while new checkpoint has it -> replace it below
            for (int blk : e.blocks) free_blocks_.push_back(blk);
            e = std::move(entries_.back());
            entries_.pop_back();
            break;
        }
    }

    std::vector<TensorSeg> segs;
    const size_t payload_bytes = build_checkpoint_segments(
        slot, &ck, pos, cfg_.kv_dtype, save_df_ring, save_df_ring, segs);
    const int need_blocks = (int)((payload_bytes + kBlockBytes - 1) / kBlockBytes);
    if (need_blocks <= 0 || need_blocks > total_blocks_) {
        return false;
    }

    // Check if evicting all non-pinned entries can satisfy need_blocks before mutating pool
    int avail_if_evict = (int)free_blocks_.size();
    for (const auto& e : entries_) {
        if (pin_hash != 0 && e.full_hash64 == pin_hash) continue;
        avail_if_evict += (int)e.blocks.size();
    }
    if (avail_if_evict < need_blocks) return false;

    while ((int)free_blocks_.size() < need_blocks) {
        int victim = -1;
        uint64_t min_lru = UINT64_MAX;
        for (int i = 0; i < (int)entries_.size(); ++i) {
            if (pin_hash != 0 && entries_[i].full_hash64 == pin_hash) continue;
            if (entries_[i].lru_seq < min_lru) {
                min_lru = entries_[i].lru_seq;
                victim = i;
            }
        }
        if (victim < 0) return false;
        for (int blk : entries_[victim].blocks) free_blocks_.push_back(blk);
        entries_[victim] = std::move(entries_.back());
        entries_.pop_back();
        ++evictions_;
    }

    Entry entry;
    entry.prefix_hash64  = prefix_h;
    entry.full_hash64    = full_h;
    entry.pos            = pos;
    entry.prev_tokens[0] = ck.prev_tokens[0];
    entry.prev_tokens[1] = ck.prev_tokens[1];
    entry.mrope_delta    = ck.mrope_delta;
    entry.has_df_ring    = save_df_ring;
    entry.df_valid_from  = save_df_ring ? ck.df_valid_from : 0;
    entry.lru_seq        = ++lru_clock_;
    entry.payload_bytes  = payload_bytes;
    entry.tokens.assign(slot.cached_tokens.begin(), slot.cached_tokens.begin() + pos);
    entry.blocks.resize(need_blocks);
    for (int i = 0; i < need_blocks; ++i) {
        entry.blocks[i] = free_blocks_.back();
        free_blocks_.pop_back();
    }

    // Stream all segments D2D into the claimed 16 MiB blocks
    uint8_t* pool_base = pool_.as<uint8_t>();
    int blk_idx = 0;
    size_t blk_off = 0;
    for (const auto& seg : segs) {
        const uint8_t* src = static_cast<const uint8_t*>(seg.ptr);
        size_t rem = seg.bytes;
        while (rem > 0) {
            const size_t chunk = std::min(rem, kBlockBytes - blk_off);
            uint8_t* dst = pool_base + (size_t)entry.blocks[blk_idx] * kBlockBytes + blk_off;
            CUDA_CHECK(cudaMemcpyAsync(dst, src, chunk, cudaMemcpyDeviceToDevice, stream));
            src     += chunk;
            rem     -= chunk;
            blk_off += chunk;
            if (blk_off == kBlockBytes) {
                blk_off = 0;
                ++blk_idx;
            }
        }
    }

    entries_.push_back(std::move(entry));
    ++saves_;
    return true;
}

bool KvL2Cache::restore_match(const KvL2Match& match,
                              SlotState& dst_slot,
                              bool restore_df_ring,
                              cudaStream_t stream,
                              bool& out_df_restored,
                              int& out_df_valid_from) {
    out_df_restored = false;
    out_df_valid_from = 0;
    if (!enabled() || !match.found) return false;

    int idx = match.entry_idx;
    if (idx < 0 || idx >= (int)entries_.size() ||
        entries_[idx].full_hash64 != match.full_hash64 ||
        entries_[idx].pos != match.pos) {
        idx = -1;
        for (int i = 0; i < (int)entries_.size(); ++i) {
            if (entries_[i].full_hash64 == match.full_hash64 && entries_[i].pos == match.pos) {
                idx = i;
                break;
            }
        }
        if (idx < 0) return false;
    }

    Entry& e = entries_[idx];
    const bool do_df = restore_df_ring && e.has_df_ring &&
                       dst_slot.df_k_ring.ptr != nullptr && dst_slot.df_v_ring.ptr != nullptr;

    for (int c = 0; c < kSlotTotalCkpts; ++c) {
        dst_slot.ckpts[c].pos = 0;
        dst_slot.ckpts[c].df_ring_populated = false;
        dst_slot.ckpts[c].df_valid_from = 0;
    }
    dst_slot.gdn_pending = 0;

    std::vector<TensorSeg> segs;
    build_checkpoint_segments(dst_slot, nullptr, e.pos, cfg_.kv_dtype, e.has_df_ring, do_df, segs);

    const uint8_t* pool_base = pool_.as<uint8_t>();
    int blk_idx = 0;
    size_t blk_off = 0;
    for (const auto& seg : segs) {
        uint8_t* dst = static_cast<uint8_t*>(seg.ptr);
        size_t rem = seg.bytes;
        while (rem > 0) {
            const size_t chunk = std::min(rem, kBlockBytes - blk_off);
            if (dst != nullptr) {
                const uint8_t* src = pool_base + (size_t)e.blocks[blk_idx] * kBlockBytes + blk_off;
                CUDA_CHECK(cudaMemcpyAsync(dst, src, chunk, cudaMemcpyDeviceToDevice, stream));
                dst += chunk;
            }
            rem     -= chunk;
            blk_off += chunk;
            if (blk_off == kBlockBytes) {
                blk_off = 0;
                ++blk_idx;
            }
        }
    }

    dst_slot.cached_tokens  = e.tokens;
    dst_slot.cached_images.clear();
    dst_slot.seq_len        = e.pos;
    dst_slot.pending_token  = -1;
    dst_slot.prev_tokens[0] = e.prev_tokens[0];
    dst_slot.prev_tokens[1] = e.prev_tokens[1];
    dst_slot.mrope_delta    = e.mrope_delta;
    dst_slot.df_ring.ctx_len = do_df ? e.pos : 0;

    out_df_restored   = do_df;
    out_df_valid_from = do_df ? e.df_valid_from : 0;
    e.lru_seq = ++lru_clock_;
    ++hits_;
    return true;
}

KvL2Stats KvL2Cache::stats() const {
    KvL2Stats st{};
    st.hits       = hits_;
    st.saves      = saves_;
    st.evictions  = evictions_;
    st.cap_bytes  = (size_t)total_blocks_ * kBlockBytes;
    st.used_bytes = (size_t)(total_blocks_ - (int)free_blocks_.size()) * kBlockBytes;
    st.entries    = (int)entries_.size();
    return st;
}

} // namespace pico
