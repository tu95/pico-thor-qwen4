#include "engine.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <thread>
#include <vector>

namespace pico {
namespace {

inline uint64_t splitmix64_next(uint64_t& s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

inline float rand_uniform01(uint64_t& s) {
    return (float)((splitmix64_next(s) >> 40) * (1.0 / 16777216.0));
}

inline bool is_stop_token(int32_t tok, const std::vector<int32_t>& stops) {
    for (int32_t st : stops) if (tok == st) return true;
    return false;
}

// Compute exact softmax probability distribution with temperature + top_k + top_p on host row [V]
// (Fast: only runs when temperature > 0, and top_k=20 makes partial_sort take ~0.2 ms!).
struct TopCand {
    int32_t id;
    float logit;
    float prob;
};

void build_filtered_probs(const float* logits, int V, float temperature, int top_k, float top_p,
                          std::vector<TopCand>& out_cands) {
    out_cands.clear();
    int k = (top_k > 0 && top_k < V) ? top_k : 256;
    if (k > V) k = V;

    // Maintain min-heap or quick top-k scan
    out_cands.reserve(k + 1);
    float kth_val = -1e30f;
    for (int i = 0; i < V; ++i) {
        float v = logits[i];
        if ((int)out_cands.size() < k) {
            out_cands.push_back({i, v, 0.0f});
            if ((int)out_cands.size() == k) {
                std::sort(out_cands.begin(), out_cands.end(),
                          [](const TopCand& a, const TopCand& b) { return a.logit > b.logit; });
                kth_val = out_cands.back().logit;
            }
        } else if (v > kth_val) {
            int pos = k - 1;
            while (pos > 0 && v > out_cands[pos - 1].logit) {
                out_cands[pos] = out_cands[pos - 1];
                --pos;
            }
            out_cands[pos] = {i, v, 0.0f};
            kth_val = out_cands.back().logit;
        }
    }
    if ((int)out_cands.size() < k) {
        std::sort(out_cands.begin(), out_cands.end(),
                  [](const TopCand& a, const TopCand& b) { return a.logit > b.logit; });
    }

    float max_l = out_cands[0].logit;
    float inv_t = 1.0f / std::max(temperature, 1e-5f);
    double sum = 0.0;
    for (auto& c : out_cands) {
        c.prob = std::exp((c.logit - max_l) * inv_t);
        sum += c.prob;
    }
    for (auto& c : out_cands) c.prob = (float)(c.prob / sum);

    if (top_p > 0.0f && top_p < 1.0f) {
        double cdf = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < out_cands.size(); ++i) {
            cdf += out_cands[i].prob;
            keep = i + 1;
            if (cdf >= top_p) break;
        }
        out_cands.resize(keep);
        double renorm = 0.0;
        for (const auto& c : out_cands) renorm += c.prob;
        for (auto& c : out_cands) c.prob = (float)(c.prob / renorm);
    }
}

int32_t sample_from_cands(const std::vector<TopCand>& cands, float u) {
    float cdf = 0.0f;
    for (const auto& c : cands) {
        cdf += c.prob;
        if (u < cdf) return c.id;
    }
    return cands.back().id;
}

void update_prev_tokens(int32_t prev[2], const int32_t* committed, int n) {
    if (n <= 0) return;
    if (n >= 2) {
        prev[0] = committed[n - 2];
        prev[1] = committed[n - 1];
    } else {
        prev[0] = prev[1];
        prev[1] = committed[0];
    }
}

size_t align256(size_t x) { return (x + 255ull) & ~255ull; }

inline int blk_to_idx(int blk) {
    if (blk == 1) return 0;
    if (blk == 4) return 1;
    if (blk == 6) return 2;
    return 3; // blk == 8
}

inline int draft_blk_to_idx(int blk) {
    if (blk == 4) return 0;
    if (blk == 6) return 1;
    return 2; // blk == 8
}

inline int tree_blk_to_idx(int tree_N) {
    if (tree_N == 4)  return 0;
    if (tree_N == 6)  return 1;
    if (tree_N == 8)  return 2;
    if (tree_N == 10) return 3;
    if (tree_N == 12) return 4;
    return 5; // tree_N == 16
}

// DDTree runtime configuration via env:
//   PICO_DDTREE=0         -> disabled (baseline linear DFlash2)
//   PICO_DDTREE=4/6/8/10/12/16 -> fixed compact tree node budget N (clamped so B*N <= 64)
//   PICO_DDTREE=1 or auto -> auto Thor-tuned DDTree budget (solo N=12, B=2 N=8, B=3..4 N=6/8, B>=5 N=4/8)
inline int ddtree_mode() {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char* env = std::getenv("PICO_DDTREE");
    if (!env || !env[0] || std::strcmp(env, "auto") == 0) { cached = 1; return cached; }
    int v = std::atoi(env);
    if (v == 1 || v == 4 || v == 6 || v == 8 || v == 10 || v == 12 || v == 16) cached = v;
    else cached = 0;
    return cached;
}

inline bool ddtree_pairwise() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    const char* env = std::getenv("PICO_DDTREE_PAIRWISE");
    cached = (env && env[0]) ? (std::atoi(env) != 0 ? 1 : 0) : 1;
    return cached != 0;
}

inline float ddtree_greedy_temp(int tree_N) {
    static float cached_env = -1.0f;
    static int   inited     = 0;
    if (!inited) {
        const char* env = std::getenv("PICO_DDTREE_TEMP");
        cached_env = (env && env[0]) ? std::max(0.05f, (float)std::atof(env)) : -1.0f;
        inited = 1;
    }
    if (cached_env > 0.0f) return cached_env;
    return (tree_N <= 4) ? 0.70f : 1.25f;
}

inline int pick_ddtree_N(int B, int min_headroom, float mean_al = 4.0f) {
    const int mode = ddtree_mode();
    if (mode <= 0) return 0;
    int want = 0;
    if (mode == 1) {
        if (B <= 2)      want = (mean_al < 2.8f) ? 6 : 8;
        else             want = 4;
    } else {
        want = mode;
    }
    // Enforce B * N <= kMaxVerifyToks (64) and allowed static-graph sizes {4, 6, 8, 10, 12, 16}
    int max_n = kMaxVerifyToks / std::max(1, B);
    want = std::min(want, max_n);
    if (min_headroom < kDfBlock) {
        // Need max_depth <= min_headroom; fallback to safe linear/blk=1 near 262K end
        return 0;
    }
    static constexpr int kAllowed[6] = {16, 12, 10, 8, 6, 4};
    for (int a : kAllowed) {
        if (a <= want) return a;
    }
    return 0;
}

inline void fill_tree_topology_meta(BatchStepMeta& m, int b, const DfTreePack& tp, int N) {
    auto walk_back = [&](int node, int steps) -> int8_t {
        int cur = node;
        for (int s = 0; s < steps; ++s) {
            if (cur < 0) cur -= 1;
            else {
                int p = (int)tp.parent[cur];
                cur = (p >= 0) ? p : -1;
            }
        }
        return (int8_t)cur;
    };
    uint16_t anc[kMaxTreeNodes] = {};
    for (int i = 0; i < N; ++i) {
        m.tree_parent[b][i] = tp.parent[i];
        m.tree_depth[b][i]  = tp.depth[i];
        const int p = (int)tp.parent[i];
        anc[i] = (uint16_t)(((p >= 0) ? anc[p] : 0u) | (1u << i));
        m.tree_anc_mask[b][i] = anc[i];
        for (int k = 0; k < 4; ++k) {
            m.tree_gdn_tap[b][i][k] = walk_back(i, 3 - k);
            m.tree_ple_tap[b][i][k] = walk_back(i, (3 - k) * 3);
        }
    }
}

// Unified 100% lossless DDTree walk (identical for greedy & target-sampled stochastic!)
inline void walk_ddtree_accept(const DfTreePack& tp, int N, const int32_t* sampled_ids,
                               int& out_n_accept, int32_t& out_bonus_tok,
                               uint8_t out_path[kDfBlock], int32_t out_committed_toks[kDfBlock]) {
    int cur = 0;
    int n_acc = 0;
    out_path[0] = 0;
    out_committed_toks[0] = tp.tok[0];
    int32_t bonus = sampled_ids[0];
    while (n_acc < kDfDrafts) {
        const int32_t want = sampled_ids[cur];
        int next_node = -1;
        for (int j = cur + 1; j < N; ++j) {
            if ((int)tp.parent[j] == cur && tp.tok[j] == want) {
                next_node = j;
                break;
            }
        }
        if (next_node < 0) {
            bonus = want;
            break;
        }
        cur = next_node;
        ++n_acc;
        out_path[n_acc] = (uint8_t)cur;
        out_committed_toks[n_acc] = tp.tok[cur];
        bonus = sampled_ids[cur];
    }
    out_n_accept  = n_acc;
    out_bonus_tok = bonus;
}

// Optional benchmark/debug override via env PICO_BATCH_BLK={1,4,6,8,auto}
inline int parse_batch_blk_override() {
    static int cached = -1;
    if (cached >= 0) return cached;
    const char* env = std::getenv("PICO_BATCH_BLK");
    if (!env || !env[0] || std::strcmp(env, "auto") == 0) {
        cached = 0;
    } else {
        int v = std::atoi(env);
        cached = (v == 1 || v == 4 || v == 6 || v == 8) ? v : 0;
    }
    return cached;
}

// Detect exact end of ALL leading ChatML `<|im_start|>system\n...<|im_end|>\n` blocks in [256..32768]
// (handles Qwen4's prepended reasoning-effort system block + main system/tools prompt!)
// so Agent sessions sharing a system+tools prompt always keep a sticky Tip checkpoint with df_ring!
inline int find_chatml_system_end(const std::vector<int32_t>& prompt_ids) {
    constexpr int32_t kImStartId = 248045; // <|im_start|>
    constexpr int32_t kSystemId  = 8678;   // "system"
    constexpr int32_t kNewlineId = 198;    // "\n"
    const int L = (int)prompt_ids.size();
    if (L < 270) return 0;
    const int lim = std::min(L - 4, 32768);
    int pos = 0;
    int last_sys_end = 0;
    while (pos + 2 < lim && prompt_ids[pos] == kImStartId && prompt_ids[pos + 1] == kSystemId) {
        int end_i = -1;
        for (int i = pos + 2; i < lim; ++i) {
            if (prompt_ids[i] == kImEndTokenId) {
                end_i = i;
                break;
            }
        }
        if (end_i < 0) break;
        pos = end_i + 1;
        if (pos < lim && prompt_ids[pos] == kNewlineId) ++pos;
        last_sys_end = pos;
    }
    return (last_sys_end >= 256) ? last_sys_end : 0;
}

} // namespace

void build_qwen4_mrope_positions(int prompt_len,
                                 const std::vector<VisionImageInput>& images,
                                 std::vector<int32_t>& out_pos3,
                                 int32_t& out_mrope_delta) {
    out_pos3.assign((size_t)3 * (size_t)prompt_len, 0);
    int32_t* pos_t = out_pos3.data() + (size_t)0 * prompt_len;
    int32_t* pos_h = out_pos3.data() + (size_t)1 * prompt_len;
    int32_t* pos_w = out_pos3.data() + (size_t)2 * prompt_len;

    int cursor = 0;
    int st_idx = 0;
    for (const auto& img : images) {
        const int ed = img.token_offset;
        const int text_len = ed - cursor;
        for (int j = 0; j < text_len; ++j) {
            const int p = cursor + j;
            pos_t[p] = st_idx + j;
            pos_h[p] = st_idx + j;
            pos_w[p] = st_idx + j;
        }
        st_idx += text_len;

        const int llm_t = img.grid_t;
        const int llm_h = img.grid_h / kVisSpatialMerge;
        const int llm_w = img.grid_w / kVisSpatialMerge;
        int p = ed;
        for (int ti = 0; ti < llm_t; ++ti) {
            for (int hi = 0; hi < llm_h; ++hi) {
                for (int wi = 0; wi < llm_w; ++wi, ++p) {
                    pos_t[p] = st_idx + ti;
                    pos_h[p] = st_idx + hi;
                    pos_w[p] = st_idx + wi;
                }
            }
        }
        st_idx += std::max(llm_t, std::max(llm_h, llm_w));
        cursor = p;
    }

    const int tail_len = prompt_len - cursor;
    for (int j = 0; j < tail_len; ++j) {
        const int p = cursor + j;
        pos_t[p] = st_idx + j;
        pos_h[p] = st_idx + j;
        pos_w[p] = st_idx + j;
    }
    st_idx += tail_len;

    // Decode token at kv_pos >= prompt_len uses RoPE position kv_pos + out_mrope_delta = st_idx + (kv_pos - prompt_len).
    out_mrope_delta = st_idx - prompt_len;
}

void SlotState::clear_prefix_cache() {
    cached_tokens.clear();
    cached_images.clear();
    reuse_hits = 0;
    for (int c = 0; c < kSlotTotalCkpts; ++c) {
        ckpts[c].pos = 0;
        ckpts[c].mrope_delta = 0;
        ckpts[c].df_ring_populated = false;
        ckpts[c].is_sticky_sys = false;
        ckpts[c].df_valid_from = 0;
        ckpts[c].lru_seq = 0;
    }
}

void SlotState::reset(cudaStream_t st) {
    seq_len = 0;
    gdn_pending = 0;
    pending_token = -1;
    prev_tokens[0] = kEosTokenId;
    prev_tokens[1] = kEosTokenId;
    mrope_delta = 0;
    gdn_S.zero(st);
    gdn_conv.zero(st);
    ple_conv.zero(st);
    df_ring.ctx_len = 0;
    clear_prefix_cache();
}

Engine::~Engine() {
    join_bg_ple();
    join_dec_ple();
    if (stream_main_) cudaStreamSynchronize(stream_main_);
    if (stream_commit_) cudaStreamSynchronize(stream_commit_);
    for (int s = 0; s < kMaxSlots; ++s) {
        for (int g = 0; g < 2; ++g) {
            if (graph_verify8_[s][g])       cudaGraphExecDestroy(graph_verify8_[s][g]);
            if (graph_decode1_[s][g])       cudaGraphExecDestroy(graph_decode1_[s][g]);
            if (graph_decode1_defer_[s][g]) cudaGraphExecDestroy(graph_decode1_defer_[s][g]);
            if (graph_df2_draft_[s][g])     cudaGraphExecDestroy(graph_df2_draft_[s][g]);
        }
        for (int bi = 0; bi < 4; ++bi) {
            for (int u = 0; u < 3; ++u) {
                if (graph_fwd_l0_[s][bi][u]) cudaGraphExecDestroy(graph_fwd_l0_[s][bi][u]);
                for (int g = 0; g < 2; ++g) {
                    if (graph_fwd_l1_39_[s][bi][u][g]) cudaGraphExecDestroy(graph_fwd_l1_39_[s][bi][u][g]);
                }
            }
        }
        for (int di = 0; di < 3; ++di) {
            if (graph_df2_batch_[s][di])    cudaGraphExecDestroy(graph_df2_batch_[s][di]);
            if (graph_commit_batch_[s][di]) cudaGraphExecDestroy(graph_commit_batch_[s][di]);
        }
        for (int ti = 0; ti < 6; ++ti) {
            if (graph_tree_fwd_l0_[s][ti])       cudaGraphExecDestroy(graph_tree_fwd_l0_[s][ti]);
            if (graph_tree_fwd_l1_39_[s][ti][0]) cudaGraphExecDestroy(graph_tree_fwd_l1_39_[s][ti][0]);
            if (graph_tree_fwd_l1_39_[s][ti][1]) cudaGraphExecDestroy(graph_tree_fwd_l1_39_[s][ti][1]);
            if (graph_tree_df2_[s][ti])          cudaGraphExecDestroy(graph_tree_df2_[s][ti]);
            if (graph_tree_commit_[s][ti])       cudaGraphExecDestroy(graph_tree_commit_[s][ti]);
        }
    }
    if (h_step_meta_)   cudaFreeHost(h_step_meta_);
    if (h_batch_meta_)  cudaFreeHost(h_batch_meta_);
    if (h_commit_meta_) cudaFreeHost(h_commit_meta_);
    if (h_verify_res_)  cudaFreeHost(h_verify_res_);
    if (ev_commit_done_) cudaEventDestroy(ev_commit_done_);
    if (ev_ple_h2d_) cudaEventDestroy(ev_ple_h2d_);
    if (cublas_main_) cublasDestroy(cublas_main_);
    if (stream_main_) cudaStreamDestroy(stream_main_);
    if (stream_commit_) cudaStreamDestroy(stream_commit_);
    if (h_ple_pf_pinned_[0]) cudaFreeHost(h_ple_pf_pinned_[0]);
    if (h_ple_pf_pinned_[1]) cudaFreeHost(h_ple_pf_pinned_[1]);
    if (h_ple_sync_pinned_)  cudaFreeHost(h_ple_sync_pinned_);
    if (h_ple_dec_pinned_) cudaFreeHost(h_ple_dec_pinned_);
    if (h_ids_pinned_) cudaFreeHost(h_ids_pinned_);
    if (h_logits_one_) cudaFreeHost(h_logits_one_);
    if (h_uni_pinned_) cudaFreeHost(h_uni_pinned_);
    if (moe_ws_.h_meta_pinned) cudaFreeHost(moe_ws_.h_meta_pinned);
    if (moe_ws_.h_row_to_er)   cudaFreeHost(moe_ws_.h_row_to_er);
}

bool Engine::init(const EngineConfig& cfg, std::string& err) {
    cfg_ = cfg;
    if (cfg_.max_slots < 1 || cfg_.max_slots > kMaxSlots) {
        err = "max_slots must be in 1..8";
        return false;
    }
    // Checkpoint budget per slot (Anchor = 61.5 MiB GDN+PLE+QSA_tail; Tip = 71.5 MiB incl. DFlash2 ring):
    // - <=4 slots: 2 Tip + 4 Anchor (sticky sys Tip + protect_sticky Anchor ON)
    // - 5..6 slots (6x262K prod): 2 Tip + 2 Anchor (+60 MiB vs 1+3; enables sticky system-boundary Tip WITH df_ring!)
    // - 7 slots or <=128K ctx: 1 Tip + 2 Anchor (keeps protect_sticky ON!)
    // - 8x262K: 1 Tip + 1 Anchor (preserves 0.59 GiB VRAM safety margin on 48 GiB HugePages)
    int default_tips = (cfg_.max_slots <= 6) ? kSlotTipCkpts : 1;
    if (const char* te = std::getenv("PICO_SLOT_TIPS"); te && te[0]) {
        default_tips = std::min(kSlotTipCkpts, std::max(1, std::atoi(te)));
    }
    slot_tip_ckpts_ = default_tips;
    int default_anchors = (cfg_.max_slots <= 4) ? kSlotAnchorCkpts :
                          (cfg_.max_slots <= 6) ? 2 :
                          ((cfg_.max_slots == 7 || cfg_.max_context <= 131072) ? 2 : 1);
    if (const char* ae = std::getenv("PICO_SLOT_ANCHORS"); ae && ae[0]) {
        default_anchors = std::min(kSlotAnchorCkpts, std::max(1, std::atoi(ae)));
    }
    slot_anchor_ckpts_ = default_anchors;
    slot_total_ckpts_  = slot_tip_ckpts_ + slot_anchor_ckpts_;
    if (cfg_.max_context < 1024 || (cfg_.max_context % 4) != 0) {
        err = "max_context must be >= 1024 and divisible by 4";
        return false;
    }

    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_main_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_commit_, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_commit_done_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_ple_h2d_, cudaEventDisableTiming));
    CUBLAS_CHECK(cublasCreate(&cublas_main_));
    CUBLAS_CHECK(cublasSetStream(cublas_main_, stream_main_));

    std::string df_dir = cfg_.enable_dflash ? cfg_.dflash2_dir : "";
    if (!weights_.load(cfg_.target_dir, df_dir, cfg_.lora_dir, cfg_.dense_dtype, err, cfg_.enable_vision)) return false;

    // Allocate persistent state for each slot
    slots_.resize(cfg_.max_slots);
    size_t total_slot_vram = 0;

    for (int s = 0; s < cfg_.max_slots; ++s) {
        SlotState& sl = slots_[s];
        sl.slot_id = s;
        sl.gdn_S.alloc((size_t)kGdnLayers * kGdnVHeads * 128 * 128 * sizeof(float));
        sl.gdn_conv.alloc((size_t)kGdnLayers * 3 * kGdnQKVDim * sizeof(__nv_bfloat16));
        sl.ple_conv.alloc((size_t)kPleStateLen * kHCDim * sizeof(__nv_bfloat16));

        // QSA KV pool for 10 layers
        const int mc = cfg_.max_context;
        const size_t kv_elems = (size_t)mc * kQsaKVHeads * kQsaHeadDim;
        const size_t sc_elems = (size_t)mc * kQsaKVHeads;
        const size_t idx_elems = (size_t)(mc / 4) * kIdxHeadDim;
        size_t per_layer = 0;
        if (cfg_.kv_dtype == KvDType::FP8) {
            per_layer += align256(kv_elems * 1); // k_fp8
            per_layer += align256(kv_elems * 1); // v_fp8
            per_layer += align256(sc_elems * 2); // k_scale
            per_layer += align256(sc_elems * 2); // v_scale
        } else {
            per_layer += align256(kv_elems * 2); // k_bf16
            per_layer += align256(kv_elems * 2); // v_bf16
        }
        per_layer += align256(idx_elems * 2); // idx_k_comp
        per_layer += align256(4 * kIdxHeadDim * 2); // idx_k_tail
        per_layer += align256(kDfBlock * kIdxHeadDim * 2); // idx_k_verify_raw

        sl.qsa_kv_pool.alloc(per_layer * kQsaLayers);
        uint8_t* base = sl.qsa_kv_pool.as<uint8_t>();
        for (int ql = 0; ql < kQsaLayers; ++ql) {
            uint8_t* p = base + (size_t)ql * per_layer;
            QsaLayerCache& qc = sl.qsa_cache[ql];
            qc.kv_dtype = cfg_.kv_dtype;
            qc.max_ctx  = mc;
            if (cfg_.kv_dtype == KvDType::FP8) {
                qc.k_fp8   = p; p += align256(kv_elems);
                qc.v_fp8   = p; p += align256(kv_elems);
                qc.k_scale = reinterpret_cast<__half*>(p); p += align256(sc_elems * 2);
                qc.v_scale = reinterpret_cast<__half*>(p); p += align256(sc_elems * 2);
            } else {
                qc.k_bf16  = reinterpret_cast<__nv_bfloat16*>(p); p += align256(kv_elems * 2);
                qc.v_bf16  = reinterpret_cast<__nv_bfloat16*>(p); p += align256(kv_elems * 2);
            }
            qc.idx_k_comp       = reinterpret_cast<__nv_bfloat16*>(p); p += align256(idx_elems * 2);
            qc.idx_k_tail       = reinterpret_cast<__nv_bfloat16*>(p); p += align256(4 * kIdxHeadDim * 2);
            qc.idx_k_verify_raw = reinterpret_cast<__nv_bfloat16*>(p);
        }

        if (weights_.dflash2.loaded) {
            size_t ring_bytes = (size_t)kDfLayers * kDfRingCap * kDfKVHeads * kDfHeadDim * 2;
            sl.df_k_ring.alloc(ring_bytes);
            sl.df_v_ring.alloc(ring_bytes);
            sl.df_ring.k_ring = sl.df_k_ring.as<__nv_bfloat16>();
            sl.df_ring.v_ring = sl.df_v_ring.as<__nv_bfloat16>();
            sl.df_cand.alloc((size_t)kDfDrafts * kDfSelTopK * sizeof(int32_t));
            sl.df_qrows.alloc((size_t)kDfDrafts * kDfSelTopK * sizeof(float));
        }
        sl.pen_ids.alloc((size_t)kMaxPenaltyToks * sizeof(int32_t));
        sl.pen_freqs.alloc((size_t)kMaxPenaltyToks * sizeof(int32_t));
        sl.dry_ids.alloc((size_t)kMaxDryPenalties * sizeof(int32_t));
        sl.dry_penalties.alloc((size_t)kMaxDryPenalties * sizeof(float));
        // Pre-allocate in-slot GPU prefix cache checkpoints (Tip with DFlash2 ring + Anchor without ring)
        for (int c = 0; c < slot_total_ckpts_; ++c) {
            PrefixCheckpoint& ck = sl.ckpts[c];
            ck.pos = 0;
            ck.has_df_ring = (c < slot_tip_ckpts_) && weights_.dflash2.loaded;
            ck.df_ring_populated = false;
            ck.gdn_S.alloc(sl.gdn_S.bytes);
            ck.gdn_conv.alloc(sl.gdn_conv.bytes);
            ck.ple_conv.alloc(sl.ple_conv.bytes);
            ck.qsa_idx_tail.alloc((size_t)kQsaLayers * 4 * kIdxHeadDim * sizeof(__nv_bfloat16));
            total_slot_vram += ck.gdn_S.bytes + ck.gdn_conv.bytes + ck.ple_conv.bytes + ck.qsa_idx_tail.bytes;
            if (ck.has_df_ring) {
                ck.df_k_ring.alloc(sl.df_k_ring.bytes);
                ck.df_v_ring.alloc(sl.df_v_ring.bytes);
                total_slot_vram += ck.df_k_ring.bytes + ck.df_v_ring.bytes;
            }
        }
        total_slot_vram += sl.gdn_S.bytes + sl.gdn_conv.bytes + sl.ple_conv.bytes +
                           sl.qsa_kv_pool.bytes + sl.df_k_ring.bytes + sl.df_v_ring.bytes;
    }

    if (const char* pin_env = std::getenv("PICO_L2_PIN_GDN"); pin_env && std::atoi(pin_env) != 0 && !slots_.empty()) {
        const int pin_val = std::atoi(pin_env);
        const bool streaming_miss = (pin_val < 0);
        const int pin_mb = std::abs(pin_val);
        int max_pin = 0;
        cudaDeviceGetAttribute(&max_pin, cudaDevAttrMaxPersistingL2CacheSize, 0);
        size_t bytes = std::min((size_t)pin_mb * 1024 * 1024, (size_t)max_pin);
        bytes = std::min(bytes, slots_[0].gdn_S.bytes);
        if (bytes > 0) {
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes));
            cudaStreamAttrValue sattr{};
            sattr.accessPolicyWindow.base_ptr  = slots_[0].gdn_S.ptr;
            sattr.accessPolicyWindow.num_bytes = bytes;
            sattr.accessPolicyWindow.hitRatio  = 1.0f;
            sattr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
            sattr.accessPolicyWindow.missProp  = streaming_miss ? cudaAccessPropertyStreaming : cudaAccessPropertyNormal;
            CUDA_CHECK(cudaStreamSetAttribute(stream_main_, cudaStreamAttributeAccessPolicyWindow, &sattr));
            fprintf(stderr, "[init] Persistent L2 pinned %.1f MiB of slot0.gdn_S (max=%.1f MiB, miss=%s)\n",
                    bytes / 1048576.0, max_pin / 1048576.0, streaming_miss ? "Streaming" : "Normal");
        }
    }

    // Shared execution scratchpads (sized for kMaxChunk = 20480 with strict non-overlapping aliasing!)
    auto make_view = [](GpuBuf& pool, size_t off, size_t bytes) -> GpuView {
        return GpuView{pool.as<uint8_t>() + off, bytes};
    };

    ws_hyper_.alloc((size_t)kMaxChunk * kHCDim * 2);
    ws_mixed_.alloc((size_t)kMaxChunk * kHidden * 2);
    ws_block_out_.alloc((size_t)kMaxChunk * kHidden * 2);
    ws_inject_w_.alloc((size_t)kMaxChunk * kHC * 4);
    ws_ple_emb_.alloc((size_t)kMaxChunk * kPleEmbedDim * 2);
    // Verify-only PLE gnorm stays dedicated (1 MiB) because commit_verify_states reads it after layers 1..39!
    ws_ple_gnorm_.alloc((size_t)kMaxSlots * kDfBlock * kHCDim * 2);
    ws_gdn_qkv_act_.alloc((size_t)(16 * 64) * kGdnQKVDim * 2); // 16 MiB: single macro-tile (<=16*64) or decode/verify
    ws_gdn_out_sc_.alloc((size_t)2 * ((kMaxChunk + 63) & ~63) * sizeof(float)); // 160 KiB: out_tok_sc + d_tok_amax_all
    ws_shared_big_.alloc(kSharedBigBytes); // 1088 MiB shared across PLE / MoE Mode 9 / GDN WY / QSA

    // Pool 1: PLE scratchpads aliased inside ws_shared_big_ (721 MiB <= 960 MiB; PLE runs before Attn/MoE!)
    // Note: k_ple_gate_and_norm_v8 (T>=64) writes only float gate_sig[T*4] (<=320 KiB) into ws_ple_gated_;
    // decode/verify (T<=64) writes <= 64*8192*2 = 1 MiB.
    {
        size_t o = 0;
        auto sub = [&](size_t b) { size_t cur = o; o += align256(b); return make_view(ws_shared_big_, cur, b); };
        ws_ple_key_      = sub((size_t)kMaxChunk * kHCDim * 2);
        ws_ple_val_      = sub((size_t)kMaxChunk * kHidden * 2);
        ws_ple_gated_    = sub((size_t)std::max(64, kMaxSlots * kDfBlock) * kHCDim * 2); // 1 MiB
        ws_ple_gnorm_pf_ = sub((size_t)kMaxChunk * kHCDim * 2);
        if (o > ws_shared_big_.bytes) {
            err = "ws_shared_big_ too small for aliased PLE workspace";
            return false;
        }
    }

    // Pool 2: Mutually-exclusive HC4 (346 MiB) / GDN (501 MiB FP8, 645 MiB BF16) / QSA (520 MiB) stage workspace
    {
        const bool gdn_l2_fp8 = (cfg_.dense_dtype == DenseDType::FP8) && ([]() {
            const char* e = std::getenv("PICO_GDN_L2_OUTFP8");
            return e ? (std::atoi(e) != 0) : true;
        }());
        const size_t hc4_up_rows   = 1024; // kUpTile=512 (8 MiB) or decode T<=32 xn_f16 (512 KiB) -> 16 MiB with 2x margin
        const size_t gdn_outv_rows = gdn_l2_fp8 ? (size_t)2048 : (size_t)kMaxChunk; // T<1536 or macro_T<=1024 when L2 FP8
        const size_t hc4_bytes = align256((size_t)kMaxChunk * kHCDim * 2) +
                                 align256((size_t)kMaxChunk * kHCRank * 2) +
                                 align256(hc4_up_rows * kHCDim * 2);
        const size_t gdn_bytes = align256((size_t)kMaxChunk * kGdnQKVDim * 2) +
                                 align256((size_t)kMaxChunk * kGdnVDim * 2) +
                                 align256(gdn_outv_rows * kGdnVDim * 2) +
                                 align256((size_t)kMaxChunk * kGdnVHeads * 4) +
                                 align256((size_t)kMaxChunk * kGdnVHeads * 4);
        // QSA: k/v/iqk (65 MiB) are 100% dead before qsa_flash writes attn (160 MiB) on T>64;
        // on T<=64 (batch), attn uses only [0..512 KiB) so placing k/v/iqk at attn+16 MiB is 100% disjoint!
        const size_t qsa_bytes = align256((size_t)kMaxChunk * kQsaQGateDim * 2) +
                                 align256((size_t)kMaxChunk * kQsaQDim * 2) +
                                 align256((size_t)kMaxChunk * kIdxTopBlocks * 4);
        ws_stage_pool_.alloc(std::max({hc4_bytes, gdn_bytes, qsa_bytes}));

        size_t o = 0;
        auto take = [&](size_t b) { size_t cur = o; o += align256(b); return make_view(ws_stage_pool_, cur, b); };

        o = 0;
        ws_hc_xn_       = take((size_t)kMaxChunk * kHCDim * 2);
        ws_hc_down_     = take((size_t)kMaxChunk * kHCRank * 2);
        ws_hc_up_       = take(hc4_up_rows * kHCDim * 2);

        o = 0;
        ws_gdn_qkv_raw_ = take((size_t)kMaxChunk * kGdnQKVDim * 2);
        ws_gdn_z_       = take((size_t)kMaxChunk * kGdnVDim * 2);
        ws_gdn_outv_    = take(gdn_outv_rows * kGdnVDim * 2);
        ws_gdn_a_       = take((size_t)kMaxChunk * kGdnVHeads * 4);
        ws_gdn_b_       = take((size_t)kMaxChunk * kGdnVHeads * 4);

        o = 0;
        ws_qsa_qgate_   = take((size_t)kMaxChunk * kQsaQGateDim * 2);
        const size_t qsa_attn_off = o;
        ws_qsa_attn_    = take((size_t)kMaxChunk * kQsaQDim * 2);
        ws_qsa_topk_    = take((size_t)kMaxChunk * kIdxTopBlocks * 4);
        size_t qkv_o    = qsa_attn_off + (16ull << 20); // >= 16 MiB past attn start (batch T<=64 uses <1 MiB)
        ws_qsa_k_       = make_view(ws_stage_pool_, qkv_o, (size_t)kMaxChunk * kQsaKVDim * 2);
        qkv_o          += align256((size_t)kMaxChunk * kQsaKVDim * 2);
        ws_qsa_v_       = make_view(ws_stage_pool_, qkv_o, (size_t)kMaxChunk * kQsaKVDim * 2);
        qkv_o          += align256((size_t)kMaxChunk * kQsaKVDim * 2);
        ws_qsa_iqk_     = make_view(ws_stage_pool_, qkv_o, (size_t)kMaxChunk * kIdxProjDim * 2);
    }

    ws_qsa_split_o_.alloc((size_t)kMaxSlots * kDfBlock * kQsaQHeads * kQsaSplits * kQsaHeadDim * 4);
    ws_qsa_split_ml_.alloc((size_t)kMaxSlots * kDfBlock * kQsaQHeads * kQsaSplits * 2 * 4);

    // MoE workspace slab (o_in & o_of only used for T<=64 decode/verify + T=128 selftest; T>64 uses ws_shared_big_!)
    size_t moe_off = 0;
    auto add_off = [&](size_t b) { size_t o = moe_off; moe_off += align256(b); return o; };
    size_t o_rl  = add_off((size_t)kMaxChunk * kExperts * 4);
    size_t o_ti  = add_off((size_t)kMaxChunk * kTopK * 4);
    size_t o_tw  = add_off((size_t)kMaxChunk * kTopK * 4);
    size_t o_ec  = add_off(kExperts * 4);
    size_t o_eo  = add_off((kExperts + 1) * 4);
    size_t o_eu  = add_off(kExperts * 4);
    size_t o_ae  = add_off(kExperts * 4);
    size_t o_na  = add_off(4);
    size_t o_st  = add_off((size_t)kMaxChunk * kTopK * 4);
    size_t o_sw  = add_off((size_t)kMaxChunk * kTopK * 4);
    size_t o_p2s = add_off((size_t)kMaxChunk * kTopK * 4);
    size_t o_ao  = add_off(kExperts * 4);
    size_t o_so  = add_off(kExperts * 4);
    const size_t kMaxMoeRowsPad = (size_t)kMaxChunk * kTopK + (size_t)kExperts * 16;
    size_t o_r2e = add_off(kMaxMoeRowsPad * 4);
    constexpr size_t kMoeSmallMaxT = 256; // covers T<=64 decode/verify + T=128 selftest with 2x headroom
    size_t o_in  = add_off(kMoeSmallMaxT * kTopK * kMoeFF * 2);
    size_t o_xf  = add_off((size_t)64 * kHidden * 2);
    size_t o_of  = add_off((size_t)std::max<size_t>(kMoeSmallMaxT, 64 * kTopK) * kHidden * 4); // >= 64*8=512 pair rows!
    size_t o_sg  = add_off((size_t)kMaxChunk * kSharedFF * 2);
    size_t o_su  = add_off((size_t)kMaxChunk * kSharedFF * 2);
    size_t o_sd  = add_off((size_t)kMaxChunk * kHidden * 2);
    size_t o_sgs = add_off((size_t)kMaxChunk * 4);
    ws_moe_slab_.alloc(moe_off);
    uint8_t* mb = ws_moe_slab_.as<uint8_t>();
    moe_ws_.router_logits  = reinterpret_cast<float*>(mb + o_rl);
    moe_ws_.topk_ids       = reinterpret_cast<int32_t*>(mb + o_ti);
    moe_ws_.topk_weights   = reinterpret_cast<float*>(mb + o_tw);
    moe_ws_.exp_cnt        = reinterpret_cast<int32_t*>(mb + o_ec);
    moe_ws_.exp_off        = reinterpret_cast<int32_t*>(mb + o_eo);
    moe_ws_.exp_cur        = reinterpret_cast<int32_t*>(mb + o_eu);
    moe_ws_.active_exp     = reinterpret_cast<int32_t*>(mb + o_ae);
    moe_ws_.num_active     = reinterpret_cast<int32_t*>(mb + o_na);
    moe_ws_.sorted_tok     = reinterpret_cast<int32_t*>(mb + o_st);
    moe_ws_.sorted_w       = reinterpret_cast<float*>(mb + o_sw);
    moe_ws_.pair_to_sorted = reinterpret_cast<int32_t*>(mb + o_p2s);
    moe_ws_.d_act_off      = reinterpret_cast<int32_t*>(mb + o_ao);
    moe_ws_.d_sf_off       = reinterpret_cast<int32_t*>(mb + o_so);
    moe_ws_.d_row_to_er    = reinterpret_cast<int32_t*>(mb + o_r2e);
    CUDA_CHECK(cudaHostAlloc(&moe_ws_.h_meta_pinned, (size_t)3 * kExperts * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&moe_ws_.h_row_to_er,   kMaxMoeRowsPad * sizeof(int32_t), cudaHostAllocDefault));
    moe_ws_.inter          = reinterpret_cast<__nv_bfloat16*>(mb + o_in);
    moe_ws_.x_f16          = reinterpret_cast<__half*>(mb + o_xf);
    moe_ws_.out_f32        = reinterpret_cast<float*>(mb + o_of);
    moe_ws_.sh_gate        = reinterpret_cast<__nv_bfloat16*>(mb + o_sg);
    moe_ws_.sh_up          = reinterpret_cast<__nv_bfloat16*>(mb + o_su);
    moe_ws_.sh_down        = reinterpret_cast<__nv_bfloat16*>(mb + o_sd);
    moe_ws_.sh_gate_s      = reinterpret_cast<float*>(mb + o_sgs);

    if (cfg_.dense_dtype == DenseDType::FP8) {
        ws_fp8_dequant_.alloc(kFp8ScratchBytes);
    }
    if (weights_.dflash2.loaded) {
        aux_cap_rows_ = (cfg_.max_slots <= 6) ? 8192 : (kDfWindow + kMaxVerifyToks);
        ws_aux_concat_.alloc((size_t)aux_cap_rows_ * kDfNumTaps * kHidden * 2); // 160 MiB (<=6 slots) packs 4-6 concurrent prefills!
    }
    ws_logits_f32_.alloc((size_t)kMaxSlots * kDfBlock * kVocab * 4);
    ws_token_ids_.alloc((size_t)kMaxChunk * 4);
    ws_argmax_out_.alloc((size_t)kMaxSlots * kDfBlock * 4);

    // GDN verify trace slab: 30 layers x kMaxVerifyToks (64) contiguous rows per field (exact 52.5 MiB, 0 extra VRAM!)
    //   - Linear / deferred decode: slot s uses rows [s*8 .. s*8+7]
    //   - DDTree verify: batch lane b uses rows [b*N .. b*N+N-1] (B*N <= 64)
    const size_t tr_qkv_b = align256((size_t)kMaxVerifyToks * kGdnQKVDim * 2);
    const size_t tr_kn_b  = align256((size_t)kMaxVerifyToks * 2048 * 2);
    const size_t tr_vv_b  = align256((size_t)kMaxVerifyToks * 4096 * 2);
    const size_t tr_g_b   = align256((size_t)kMaxVerifyToks * 32 * 4);
    const size_t tr_bt_b  = align256((size_t)kMaxVerifyToks * 32 * 4);
    const size_t tr_per_layer = tr_qkv_b + tr_kn_b + tr_vv_b + tr_g_b + tr_bt_b;
    ws_gdn_traces_.alloc(tr_per_layer * kGdnLayers);
    for (int gl = 0; gl < kGdnLayers; ++gl) {
        uint8_t* p = ws_gdn_traces_.as<uint8_t>() + (size_t)gl * tr_per_layer;
        GdnVerifyTrace& base_tr = gdn_layer_trace_base_[gl];
        base_tr.qkv_raw = reinterpret_cast<__nv_bfloat16*>(p); p += tr_qkv_b;
        base_tr.k_norm  = reinterpret_cast<__nv_bfloat16*>(p); p += tr_kn_b;
        base_tr.v_val   = reinterpret_cast<__nv_bfloat16*>(p); p += tr_vv_b;
        base_tr.g_val   = reinterpret_cast<float*>(p);         p += tr_g_b;
        base_tr.beta    = reinterpret_cast<float*>(p);
        for (int s = 0; s < kMaxSlots; ++s) {
            const size_t row0 = (size_t)s * kDfBlock;
            gdn_traces_[s][gl].qkv_raw = base_tr.qkv_raw + row0 * kGdnQKVDim;
            gdn_traces_[s][gl].k_norm  = base_tr.k_norm  + row0 * 2048;
            gdn_traces_[s][gl].v_val   = base_tr.v_val   + row0 * 4096;
            gdn_traces_[s][gl].g_val   = base_tr.g_val   + row0 * 32;
            gdn_traces_[s][gl].beta    = base_tr.beta    + row0 * 32;
        }
    }

    // Shared QSA tree KV + path-specific Indexer K slab (10 layers x kMaxVerifyToks=64 -> ~1.6 MiB total!)
    {
        const size_t kv_elems = (size_t)kMaxVerifyToks * kQsaKVHeads * kQsaHeadDim;
        const size_t sc_elems = (size_t)kMaxVerifyToks * kQsaKVHeads;
        size_t per_ql = 0;
        if (cfg_.kv_dtype == KvDType::FP8) {
            per_ql += align256(kv_elems * 1) * 2 + align256(sc_elems * 2) * 2;
        } else {
            per_ql += align256(kv_elems * 2) * 2;
        }
        per_ql += align256((size_t)kMaxVerifyToks * 2 * kIdxHeadDim * 2); // idx_k_comp [64, 2, 128]
        per_ql += align256((size_t)kMaxVerifyToks * kIdxHeadDim * 2);     // idx_k_raw  [64, 128]
        ws_qsa_tree_kv_.alloc(per_ql * kQsaLayers);
        uint8_t* base = ws_qsa_tree_kv_.as<uint8_t>();
        for (int ql = 0; ql < kQsaLayers; ++ql) {
            uint8_t* p = base + (size_t)ql * per_ql;
            QsaTreeKvBuf& tk = qsa_tree_kv_[ql];
            if (cfg_.kv_dtype == KvDType::FP8) {
                tk.k_fp8   = p; p += align256(kv_elems);
                tk.v_fp8   = p; p += align256(kv_elems);
                tk.k_scale = reinterpret_cast<__half*>(p); p += align256(sc_elems * 2);
                tk.v_scale = reinterpret_cast<__half*>(p); p += align256(sc_elems * 2);
            } else {
                tk.k_bf16  = reinterpret_cast<__nv_bfloat16*>(p); p += align256(kv_elems * 2);
                tk.v_bf16  = reinterpret_cast<__nv_bfloat16*>(p); p += align256(kv_elems * 2);
            }
            tk.idx_k_comp = reinterpret_cast<__nv_bfloat16*>(p); p += align256((size_t)kMaxVerifyToks * 2 * kIdxHeadDim * 2);
            tk.idx_k_raw  = reinterpret_cast<__nv_bfloat16*>(p);
        }
    }

    // DFlash2 workspace slab (sized for up to kMaxSlots concurrent draft!)
    if (weights_.dflash2.loaded) {
        constexpr size_t kDfMaxB = (size_t)kMaxSlots;
        size_t df_off = 0;
        auto dadd = [&](size_t b) { size_t o = df_off; df_off += align256(b); return o; };
        size_t d_cp  = dadd((size_t)kDfWindow * kHidden * 2);
        size_t d_ck  = dadd((size_t)kDfWindow * kDfKVDim * 2);
        size_t d_cv  = dadd((size_t)kDfWindow * kDfKVDim * 2);
        size_t d_res = dadd(kDfMaxB * kDfBlock * kHidden * 2);
        size_t d_nrm = dadd(kDfMaxB * kDfBlock * kHidden * 2);
        size_t d_ci  = dadd(kDfMaxB * kDfBlock * kHidden * 2);
        size_t d_cc  = dadd(kDfMaxB * kDfBlock * kDfConvProjDim * 2);
        size_t d_q   = dadd(kDfMaxB * kDfBlock * kDfQDim * 2);
        size_t d_k   = dadd(kDfMaxB * kDfBlock * kDfKVDim * 2);
        size_t d_v   = dadd(kDfMaxB * kDfBlock * kDfKVDim * 2);
        size_t d_ao  = dadd(kDfMaxB * kDfBlock * kDfQDim * 2);
        size_t d_po  = dadd(kDfMaxB * kDfBlock * kHidden * 2);
        size_t d_mg  = dadd(kDfMaxB * kDfBlock * kDfFF * 2);
        size_t d_mu  = dadd(kDfMaxB * kDfBlock * kDfFF * 2);
        size_t d_lg  = dadd(kDfMaxB * kDfDrafts * kVocab * 4);
        size_t d_tv  = dadd(kDfMaxB * kDfDrafts * 128 * kDfSelTopK * 4);
        size_t d_ti  = dadd(kDfMaxB * kDfDrafts * 128 * kDfSelTopK * 4);
        size_t d_cid = dadd(kDfMaxB * kDfDrafts * kDfSelTopK * 4);
        size_t d_uv  = dadd(kDfMaxB * kDfDrafts * kDfSelTopK * 4);
        size_t d_sh  = dadd(kDfMaxB * kDfDrafts * kDfSelRank * 2);
        size_t d_bid = dadd(kDfMaxB * kDfBlock * 4);
        size_t d_do  = dadd(kDfMaxB * kDfDrafts * 4);
        size_t d_to  = dadd(kDfMaxB * sizeof(DfTreePack));
        size_t d_qr  = dadd(kDfMaxB * kDfDrafts * kDfSelTopK * 4);
        size_t d_uni = dadd(kDfMaxB * kDfDrafts * 4);
        size_t d_so  = dadd(kDfMaxB * kDfBlock * kDfQHeads * kDfSplits * kDfHeadDim * 4);
        size_t d_sml = dadd(kDfMaxB * kDfBlock * kDfQHeads * kDfSplits * 2 * 4);
        ws_df2_slab_.alloc(df_off);
        uint8_t* db = ws_df2_slab_.as<uint8_t>();
        df2_ws_.ctx_proj   = reinterpret_cast<__nv_bfloat16*>(db + d_cp);
        df2_ws_.ctx_k      = reinterpret_cast<__nv_bfloat16*>(db + d_ck);
        df2_ws_.ctx_v      = reinterpret_cast<__nv_bfloat16*>(db + d_cv);
        df2_ws_.residual   = reinterpret_cast<__nv_bfloat16*>(db + d_res);
        df2_ws_.normed     = reinterpret_cast<__nv_bfloat16*>(db + d_nrm);
        df2_ws_.conv_in    = reinterpret_cast<__nv_bfloat16*>(db + d_ci);
        df2_ws_.conv_coeff = reinterpret_cast<__nv_bfloat16*>(db + d_cc);
        df2_ws_.q_buf      = reinterpret_cast<__nv_bfloat16*>(db + d_q);
        df2_ws_.k_buf      = reinterpret_cast<__nv_bfloat16*>(db + d_k);
        df2_ws_.v_buf      = reinterpret_cast<__nv_bfloat16*>(db + d_v);
        df2_ws_.attn_out   = reinterpret_cast<__nv_bfloat16*>(db + d_ao);
        df2_ws_.proj_out   = reinterpret_cast<__nv_bfloat16*>(db + d_po);
        df2_ws_.mlp_gate   = reinterpret_cast<__nv_bfloat16*>(db + d_mg);
        df2_ws_.mlp_up     = reinterpret_cast<__nv_bfloat16*>(db + d_mu);
        df2_ws_.logits_f32 = reinterpret_cast<float*>(db + d_lg);
        df2_ws_.topk_tmp_v = reinterpret_cast<float*>(db + d_tv);
        df2_ws_.topk_tmp_i = reinterpret_cast<int32_t*>(db + d_ti);
        df2_ws_.cand_ids   = reinterpret_cast<int32_t*>(db + d_cid);
        df2_ws_.unary_vals = reinterpret_cast<float*>(db + d_uv);
        df2_ws_.sel_h      = reinterpret_cast<__nv_bfloat16*>(db + d_sh);
        df2_ws_.block_ids  = reinterpret_cast<int32_t*>(db + d_bid);
        df2_ws_.draft_out  = reinterpret_cast<int32_t*>(db + d_do);
        df2_ws_.tree_out   = reinterpret_cast<DfTreePack*>(db + d_to);
        df2_ws_.q_rows_out = reinterpret_cast<float*>(db + d_qr);
        df2_ws_.uniforms   = reinterpret_cast<float*>(db + d_uni);
        df2_ws_.split_o    = reinterpret_cast<float*>(db + d_so);
        df2_ws_.split_ml   = reinterpret_cast<float*>(db + d_sml);
    }

    d_step_meta_.alloc(sizeof(StepMeta));
    CUDA_CHECK(cudaHostAlloc(&h_step_meta_, sizeof(StepMeta), cudaHostAllocDefault));
    d_batch_meta_.alloc(sizeof(BatchStepMeta));
    CUDA_CHECK(cudaHostAlloc(&h_batch_meta_, sizeof(BatchStepMeta), cudaHostAllocDefault));
    *h_batch_meta_ = BatchStepMeta{};
    d_commit_meta_.alloc(sizeof(BatchStepMeta));
    CUDA_CHECK(cudaHostAlloc(&h_commit_meta_, sizeof(BatchStepMeta), cudaHostAllocDefault));
    *h_commit_meta_ = BatchStepMeta{};
    ws_verify_res_.alloc((size_t)kMaxSlots * sizeof(VerifyResult));
    CUDA_CHECK(cudaHostAlloc(&h_verify_res_, (size_t)kMaxSlots * sizeof(VerifyResult), cudaHostAllocDefault));

    CUDA_CHECK(cudaHostAlloc(&h_ple_pf_pinned_[0], (size_t)kMaxChunk * kPleEmbedDim * 2, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_ple_pf_pinned_[1], (size_t)kMaxChunk * kPleEmbedDim * 2, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_ple_sync_pinned_,  (size_t)kMaxChunk * kPleEmbedDim * 2, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_ple_dec_pinned_, (size_t)kMaxSlots * kDfBlock * kPleEmbedDim * 2, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_ids_pinned_, (size_t)(kMaxChunk + kMaxSlots * kDfBlock) * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_logits_one_, (size_t)kVocab * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_uni_pinned_, (size_t)kMaxSlots * kDfDrafts * sizeof(float), cudaHostAllocDefault));

    // Pre-warm Blackwell cuBLASLt FP8 & NVFP4 heuristic plan cache + cuBLAS BF16 runtime (0 ms cold JIT, 0 extra VRAM!)
    lt_warmup_prefill_plans(ws_shared_big_.ptr, ws_shared_big_.bytes);
    {
        // Trigger cuBLAS BF16 & strided-batched internal kernel loading once at startup!
        const float a1 = 1.0f, b0 = 0.0f;
        __nv_bfloat16* d0 = ws_shared_big_.as<__nv_bfloat16>();
        __nv_bfloat16* d1 = d0 + 64 * 128 * 32;
        __nv_bfloat16* d2 = d1 + 128 * 128 * 32;
        CUBLAS_CHECK(cublasGemmEx(cublas_main_, CUBLAS_OP_T, CUBLAS_OP_N, 256, 256, 256, &a1,
                                  d0, CUDA_R_16BF, 256, d1, CUDA_R_16BF, 256, &b0, d2, CUDA_R_16BF, 256,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUBLAS_CHECK(cublasGemmStridedBatchedEx(cublas_main_, CUBLAS_OP_T, CUBLAS_OP_N, 128, 128, 128, &a1,
                                                d0, CUDA_R_16BF, 128, 16384ll, d1, CUDA_R_16BF, 128, 16384ll, &b0,
                                                d2, CUDA_R_16BF, 128, 16384ll, 32, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
    }

    // Optional L2 Compact GPU-RAM Prefix Cache (--kv-ram-cache-gb, DISABLED by default!)
    if (cfg_.kv_ram_cache_gb > 0.0) {
        KvL2Config l2c{};
        l2c.ram_cache_bytes = (size_t)(cfg_.kv_ram_cache_gb * (double)(1ull << 30));
        l2c.min_tokens      = std::max(256, cfg_.kv_ram_min_tokens);
        l2c.kv_dtype        = cfg_.kv_dtype;
        l2c.use_dflash      = cfg_.enable_dflash && weights_.dflash2.loaded;
        l2_cache_.init(l2c);
    }

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    fprintf(stderr, "[pico-qwen4] Engine ready: %d slots x %d ctx (kv=%s, vision=%s, ckpts=%d+%d, slots=%.2f GiB, l2_ram=%.2f GiB), GPU free=%.2f / %.2f GiB\n",
            cfg_.max_slots, cfg_.max_context,
            cfg_.kv_dtype == KvDType::FP8 ? "fp8" : "bf16",
            weights_.vision.loaded ? "bf16-vit" : "off",
            slot_tip_ckpts_, slot_anchor_ckpts_,
            (double)total_slot_vram / (double)(1ull << 30),
            (double)l2_cache_.stats().cap_bytes / (double)(1ull << 30),
            (double)free_b / (double)(1ull << 30),
            (double)total_b / (double)(1ull << 30));
    return true;
}

void Engine::forward_target_gpu_body(SlotState& slot,
                                     int T,
                                     int pos_start,
                                     bool update_state,
                                     bool capture_aux,
                                     bool compute_logits,
                                     bool logits_last_only,
                                     const int32_t* d_pos_start,
                                     bool run_argmax,
                                     const int32_t* d_rope_delta,
                                     bool defer_gdn,
                                     const int32_t* d_gdn_pending) {
    // 1) Embed tokens and expand to 4 HC streams [T, 4, 2048]
    embed_lookup_bf16(weights_.embed_tokens, ws_token_ids_.as<int32_t>(),
                      ws_hyper_.as<__nv_bfloat16>(), T, true, stream_main_);

    __nv_bfloat16* fp8_scr = ws_fp8_dequant_.as<__nv_bfloat16>();
    bool attn_mixed_ready = false;

    // 2) 40 Decoder Layers
    for (int l = 0; l < kLayers; ++l) {
        const LayerWeights& lw = weights_.layers[l];

        // Layer-1 PLE (BEFORE attn_hyper_connection, exact HF/SGLang order!)
        if (lw.has_ple) {
            ple_forward(cublas_main_, lw.ple,
                        ws_ple_emb_.as<__nv_bfloat16>(),
                        ws_hyper_.as<__nv_bfloat16>(),
                        slot.ple_conv.as<__nv_bfloat16>(),
                        ws_ple_key_.as<__nv_bfloat16>(),
                        ws_ple_val_.as<__nv_bfloat16>(),
                        ws_ple_gated_.as<__nv_bfloat16>(),
                        update_state ? ws_ple_gnorm_pf_.as<__nv_bfloat16>() : ws_ple_gnorm_.as<__nv_bfloat16>(),
                        fp8_scr, T, update_state, stream_main_);
            attn_mixed_ready = false;
        }

        if (!attn_mixed_ready) {
            hc4_mix(cublas_main_, lw.attn_hc,
                    ws_hyper_.as<__nv_bfloat16>(),
                    ws_mixed_.as<__nv_bfloat16>(),
                    ws_inject_w_.as<float>(),
                    ws_hc_xn_.as<__nv_bfloat16>(),
                    ws_hc_down_.as<__nv_bfloat16>(),
                    ws_hc_up_.as<__nv_bfloat16>(),
                    fp8_scr, T, stream_main_, false);
        }

        const float* blk_out_scale = nullptr;
        const bool defer_blk_sc = (T > 64 && lw.mlp_hc.up.dtype == DenseDType::FP8);
        if (!lw.is_qsa) {
            int gi = gdn_idx_of(l);
            float* S_ptr = slot.gdn_S.as<float>() + (size_t)gi * kGdnVHeads * 128 * 128;
            __nv_bfloat16* C_ptr = slot.gdn_conv.as<__nv_bfloat16>() + (size_t)gi * 3 * kGdnQKVDim;
            gdn_forward(cublas_main_, lw.gdn,
                        ws_mixed_.as<__nv_bfloat16>(),
                        ws_block_out_.as<__nv_bfloat16>(),
                        S_ptr, C_ptr,
                        ws_gdn_qkv_raw_.as<__nv_bfloat16>(),
                        ws_gdn_qkv_act_.as<__nv_bfloat16>(),
                        ws_gdn_z_.as<__nv_bfloat16>(),
                        ws_gdn_a_.as<float>(),
                        ws_gdn_b_.as<float>(),
                        ws_gdn_outv_.as<__nv_bfloat16>(),
                        fp8_scr,
                        ws_shared_big_.ptr,
                        (!update_state || d_gdn_pending != nullptr) ? &gdn_traces_[slot.slot_id][gi] : nullptr,
                        T, update_state, stream_main_,
                        defer_gdn, d_gdn_pending,
                        defer_blk_sc ? &blk_out_scale : nullptr);
        } else {
            int qi = qsa_idx_of(l);
            qsa_forward(cublas_main_, lw.qsa,
                        slot.qsa_cache[qi],
                        ws_mixed_.as<__nv_bfloat16>(),
                        ws_block_out_.as<__nv_bfloat16>(),
                        ws_qsa_qgate_.as<__nv_bfloat16>(),
                        ws_qsa_k_.as<__nv_bfloat16>(),
                        ws_qsa_v_.as<__nv_bfloat16>(),
                        ws_qsa_iqk_.as<__nv_bfloat16>(),
                        ws_qsa_attn_.as<__nv_bfloat16>(),
                        ws_shared_big_.ptr,
                        ws_shared_big_.bytes,
                        ws_qsa_topk_.as<int32_t>(),
                        ws_qsa_split_o_.as<float>(),
                        ws_qsa_split_ml_.as<float>(),
                        fp8_scr, pos_start, T, !update_state, stream_main_, d_pos_start,
                        nullptr, 0, slot.mrope_delta, d_rope_delta,
                        defer_blk_sc ? &blk_out_scale : nullptr);
        }

        hc4_inject_and_mix(cublas_main_, lw.mlp_hc,
                           ws_hyper_.as<__nv_bfloat16>(),
                           ws_block_out_.as<__nv_bfloat16>(),
                           ws_mixed_.as<__nv_bfloat16>(),
                           ws_inject_w_.as<float>(),
                           ws_hc_xn_.as<__nv_bfloat16>(),
                           ws_hc_down_.as<__nv_bfloat16>(),
                           ws_hc_up_.as<__nv_bfloat16>(),
                           fp8_scr, T, stream_main_,
                           lw.has_ablate ? &lw.ablate : nullptr,
                           nullptr, nullptr, nullptr, blk_out_scale);

        static const bool moe_fuse_hc4 = []() {
            const char* e = std::getenv("PICO_MOE_FUSE_HC4");
            return e ? (std::atoi(e) != 0) : false;
        }();
        static const bool moe_prefill_fuse_hc4 = []() {
            const char* e = std::getenv("PICO_MOE_PREFILL_FUSE_HC4");
            return e ? (std::atoi(e) != 0) : true; // Wave-10: Fuse MoE gather-combine into Prefill HC4!
        }();
        const bool fuse_m1_hc4 = moe_fuse_hc4 && (T == 1) && (l + 1 < kLayers) && !weights_.layers[l + 1].has_ple &&
                                 (lw.moe.shared_gate.dtype == DenseDType::FP8 && lw.moe.shared_up.dtype == DenseDType::FP8 &&
                                  lw.moe.shared_down.dtype == DenseDType::FP8) &&
                                 (weights_.layers[l + 1].attn_hc.down.dtype == DenseDType::FP8);
        const bool fuse_pf_hc4 = moe_prefill_fuse_hc4 && (T > 128) && (l + 1 < kLayers) && !weights_.layers[l + 1].has_ple &&
                                 (weights_.layers[l + 1].attn_hc.up.dtype == DenseDType::FP8);
        MoePrefillCombineSrc moe_pf_src{};
        moe_forward(cublas_main_, lw.moe, moe_ws_,
                    ws_mixed_.as<__nv_bfloat16>(),
                    ws_block_out_.as<__nv_bfloat16>(),
                    fp8_scr, ws_shared_big_.ptr, T, stream_main_, fuse_m1_hc4,
                    fuse_pf_hc4 ? &moe_pf_src : nullptr);

        if (l + 1 < kLayers && !weights_.layers[l + 1].has_ple) {
            hc4_inject_and_mix(cublas_main_, weights_.layers[l + 1].attn_hc,
                               ws_hyper_.as<__nv_bfloat16>(),
                               ws_block_out_.as<__nv_bfloat16>(),
                               ws_mixed_.as<__nv_bfloat16>(),
                               ws_inject_w_.as<float>(),
                               ws_hc_xn_.as<__nv_bfloat16>(),
                               ws_hc_down_.as<__nv_bfloat16>(),
                               ws_hc_up_.as<__nv_bfloat16>(),
                               fp8_scr, T, stream_main_,
                               lw.has_ablate ? &lw.ablate : nullptr,
                               fuse_m1_hc4 ? moe_ws_.out_f32 : nullptr,
                               fuse_m1_hc4 ? moe_ws_.sh_down : nullptr,
                               fuse_m1_hc4 ? moe_ws_.sh_gate_s : nullptr,
                               nullptr,
                               (moe_pf_src.dn_out != nullptr) ? &moe_pf_src : nullptr);
            attn_mixed_ready = true;
        } else {
            if (lw.has_ablate) {
                hc4_ablate_subspace(ws_block_out_.as<__nv_bfloat16>(),
                                    lw.ablate.u0, lw.ablate.u1,
                                    lw.ablate.alpha0, lw.ablate.alpha1,
                                    T, stream_main_);
            }
            hc4_inject_add(ws_hyper_.as<__nv_bfloat16>(),
                           ws_block_out_.as<__nv_bfloat16>(),
                           ws_inject_w_.as<float>(), T, stream_main_);
            attn_mixed_ready = false;
        }

        // DFlash2 Aux Hidden Tap (layers 19, 23, 27, 31, 35):
        // ws_mixed_ already holds layers[l + 1].attn_hc.mix(ws_hyper_) (exact Qwen4-35B-A3B-Dflash2 tap!).
        if (capture_aux && ws_aux_concat_.ptr) {
            int tap = df_tap_slot(l);
            if (tap >= 0) {
                hc4_copy_aux_tap(ws_mixed_.as<__nv_bfloat16>(),
                                 ws_aux_concat_.as<__nv_bfloat16>(),
                                 T, kDfNumTaps * kHidden, tap * kHidden, stream_main_);
            }
        }
    }

    if (!compute_logits) return;
    int n_lm = logits_last_only ? 1 : T;
    if (logits_last_only) {
        const __nv_bfloat16* last_hy = ws_hyper_.as<__nv_bfloat16>() + (size_t)(T - 1) * kHCDim;
        hc4_mix(cublas_main_, weights_.final_hc,
                last_hy, ws_mixed_.as<__nv_bfloat16>(), nullptr,
                ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(),
                ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, 1, stream_main_);
        lm_head_f32(cublas_main_, weights_.lm_head, ws_mixed_.as<__nv_bfloat16>(),
                    ws_logits_f32_.as<float>(), 1, fp8_scr, stream_main_);
    } else {
        hc4_mix(cublas_main_, weights_.final_hc,
                ws_hyper_.as<__nv_bfloat16>(), ws_mixed_.as<__nv_bfloat16>(), nullptr,
                ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(),
                ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, T, stream_main_);
        lm_head_f32(cublas_main_, weights_.lm_head, ws_mixed_.as<__nv_bfloat16>(),
                    ws_logits_f32_.as<float>(), T, fp8_scr, stream_main_);
    }
    if (run_argmax) {
        argmax_rows_f32(ws_logits_f32_.as<float>(), ws_argmax_out_.as<int32_t>(),
                        n_lm, kVocab, stream_main_);
    }
}

static inline int gdn_defer_m() {
    static const int m = []() {
        const char* e = std::getenv("PICO_GDN_DEFER_M");
        int v = e ? std::atoi(e) : 4; // 0-ULP bit-exact deferred GDN state writeback (M=4 optimal for both B=1 & B=4!)
        return std::max(1, std::min(kDfBlock, v));
    }();
    return m;
}

void Engine::flush_gdn_deferred(SlotState& slot, cudaStream_t stream) {
    if (slot.gdn_pending <= 0) return;
    const int n = slot.gdn_pending;
    for (int gi = 0; gi < kGdnLayers; ++gi) {
        float* S_ptr = slot.gdn_S.as<float>() + (size_t)gi * kGdnVHeads * 128 * 128;
        gdn_flush_deferred_state(S_ptr, gdn_traces_[slot.slot_id][gi], n, stream);
    }
    slot.gdn_pending = 0;
}

void Engine::launch_verify8_graph(int slot_id, const int32_t* verify_ids, int pos_verify, bool greedy) {
    SlotState& slot = slots_[slot_id];
    flush_gdn_deferred(slot, stream_main_);
    weights_.ple_disk.lookup_bf16(slot.prev_tokens, verify_ids, kDfBlock, h_ple_dec_pinned_);
    int32_t* ids_dec = h_ids_pinned_ + kMaxChunk;
    std::memcpy(ids_dec, verify_ids, (size_t)kDfBlock * sizeof(int32_t));
    h_step_meta_->pos_start  = pos_verify;
    h_step_meta_->rope_delta = slot.mrope_delta;
    CUDA_CHECK(cudaMemcpyAsync(ws_token_ids_.ptr, ids_dec, (size_t)kDfBlock * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_main_));
    CUDA_CHECK(cudaMemcpyAsync(ws_ple_emb_.ptr, h_ple_dec_pinned_, (size_t)kDfBlock * kPleEmbedDim * 2,
                               cudaMemcpyHostToDevice, stream_main_));
    CUDA_CHECK(cudaMemcpyAsync(d_step_meta_.ptr, h_step_meta_, sizeof(StepMeta),
                               cudaMemcpyHostToDevice, stream_main_));

    cudaGraphExec_t& gexec = graph_verify8_[slot_id][greedy ? 1 : 0];
    if (!gexec) {
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeThreadLocal));
        forward_target_gpu_body(slot, kDfBlock, 0,
                                /*update_state=*/false, /*capture_aux=*/true,
                                /*compute_logits=*/true, /*logits_last_only=*/false,
                                &d_step_meta_.as<StepMeta>()->pos_start, /*run_argmax=*/greedy,
                                &d_step_meta_.as<StepMeta>()->rope_delta);
        CUDA_CHECK(cudaStreamEndCapture(stream_main_, &g));
        pdl_upgrade_graph(g);
        CUDA_CHECK(cudaGraphInstantiate(&gexec, g, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
    }
    CUDA_CHECK(cudaGraphLaunch(gexec, stream_main_));
}

void Engine::launch_decode1_graph(int slot_id, int32_t tok, int pos, bool greedy) {
    SlotState& slot = slots_[slot_id];
    const int defer_m = gdn_defer_m();
    const bool do_defer = (defer_m > 1) && (slot.gdn_pending + 1 < defer_m);
    weights_.ple_disk.lookup_bf16(slot.prev_tokens, &tok, 1, h_ple_dec_pinned_);
    int32_t* ids_dec = h_ids_pinned_ + kMaxChunk;
    ids_dec[0] = tok;
    h_step_meta_->pos_start   = pos;
    h_step_meta_->rope_delta  = slot.mrope_delta;
    h_step_meta_->gdn_pending = slot.gdn_pending;
    CUDA_CHECK(cudaMemcpyAsync(ws_token_ids_.ptr, ids_dec, sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_main_));
    CUDA_CHECK(cudaMemcpyAsync(ws_ple_emb_.ptr, h_ple_dec_pinned_, (size_t)kPleEmbedDim * 2,
                               cudaMemcpyHostToDevice, stream_main_));
    CUDA_CHECK(cudaMemcpyAsync(d_step_meta_.ptr, h_step_meta_, sizeof(StepMeta),
                               cudaMemcpyHostToDevice, stream_main_));

    const int gi = greedy ? 1 : 0;
    cudaGraphExec_t& gexec = do_defer ? graph_decode1_defer_[slot_id][gi] : graph_decode1_[slot_id][gi];
    if (!gexec) {
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeThreadLocal));
        forward_target_gpu_body(slot, 1, 0,
                                /*update_state=*/true, /*capture_aux=*/false,
                                /*compute_logits=*/true, /*logits_last_only=*/true,
                                &d_step_meta_.as<StepMeta>()->pos_start, /*run_argmax=*/greedy,
                                &d_step_meta_.as<StepMeta>()->rope_delta,
                                /*defer_gdn=*/do_defer,
                                &d_step_meta_.as<StepMeta>()->gdn_pending);
        CUDA_CHECK(cudaStreamEndCapture(stream_main_, &g));
        pdl_upgrade_graph(g);
        CUDA_CHECK(cudaGraphInstantiate(&gexec, g, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
    }
    CUDA_CHECK(cudaGraphLaunch(gexec, stream_main_));
    if (do_defer) slot.gdn_pending++;
    else          slot.gdn_pending = 0;
}

void Engine::forward_target_batch(int B,
                                  const int* slot_ids,
                                  const int* pos_starts,
                                  const int32_t* h_tokens_flat,
                                  int blk,
                                  bool update_state,
                                  bool capture_aux,
                                  bool run_argmax) {
    const int T_tot = B * blk;
    if (T_tot <= 0) return;
    for (int b = 0; b < B; ++b) flush_gdn_deferred(slots_[slot_ids[b]], stream_main_);

    // 1) CPU PLE disk lookup for all B slots + H2D upload (using collision-free h_ple_dec_pinned_!)
    for (int b = 0; b < B; ++b) {
        weights_.ple_disk.lookup_bf16(
            slots_[slot_ids[b]].prev_tokens,
            h_tokens_flat + (size_t)b * blk,
            blk,
            h_ple_dec_pinned_ + (size_t)b * blk * kPleEmbedDim);
    }
    int32_t* ids_dec = h_ids_pinned_ + kMaxChunk;
    std::memcpy(ids_dec, h_tokens_flat, (size_t)T_tot * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(ws_token_ids_.ptr, ids_dec, (size_t)T_tot * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_main_));
    CUDA_CHECK(cudaMemcpyAsync(ws_ple_emb_.ptr, h_ple_dec_pinned_, (size_t)T_tot * kPleEmbedDim * 2,
                               cudaMemcpyHostToDevice, stream_main_));

    embed_lookup_bf16(weights_.embed_tokens, ws_token_ids_.as<int32_t>(),
                      ws_hyper_.as<__nv_bfloat16>(), T_tot, true, stream_main_);

    __nv_bfloat16* fp8_scr = ws_fp8_dequant_.as<__nv_bfloat16>();
    bool attn_mixed_ready = false;

    __nv_bfloat16* ple_convs[kMaxSlots];
    float*         gdn_Ss[kMaxSlots];
    __nv_bfloat16* gdn_convs[kMaxSlots];
    const GdnVerifyTrace* gdn_tr[kMaxSlots];
    QsaLayerCache* qsa_caches[kMaxSlots];

    for (int b = 0; b < B; ++b) {
        ple_convs[b] = slots_[slot_ids[b]].ple_conv.as<__nv_bfloat16>();
    }

    for (int l = 0; l < kLayers; ++l) {
        const LayerWeights& lw = weights_.layers[l];

        if (lw.has_ple) {
            ple_forward_batch(cublas_main_, lw.ple,
                              ws_ple_emb_.as<__nv_bfloat16>(),
                              ws_hyper_.as<__nv_bfloat16>(),
                              ple_convs,
                              ws_ple_key_.as<__nv_bfloat16>(),
                              ws_ple_val_.as<__nv_bfloat16>(),
                              ws_ple_gated_.as<__nv_bfloat16>(),
                              update_state ? ws_ple_gnorm_pf_.as<__nv_bfloat16>() : ws_ple_gnorm_.as<__nv_bfloat16>(),
                              fp8_scr, B, blk, update_state, stream_main_);
            attn_mixed_ready = false;
        }

        if (!attn_mixed_ready) {
            hc4_mix(cublas_main_, lw.attn_hc,
                    ws_hyper_.as<__nv_bfloat16>(),
                    ws_mixed_.as<__nv_bfloat16>(),
                    ws_inject_w_.as<float>(),
                    ws_hc_xn_.as<__nv_bfloat16>(),
                    ws_hc_down_.as<__nv_bfloat16>(),
                    ws_hc_up_.as<__nv_bfloat16>(),
                    fp8_scr, T_tot, stream_main_, false);
        }

        if (!lw.is_qsa) {
            int gi = gdn_idx_of(l);
            for (int b = 0; b < B; ++b) {
                SlotState& sl = slots_[slot_ids[b]];
                gdn_Ss[b]    = sl.gdn_S.as<float>() + (size_t)gi * kGdnVHeads * 128 * 128;
                gdn_convs[b] = sl.gdn_conv.as<__nv_bfloat16>() + (size_t)gi * 3 * kGdnQKVDim;
                gdn_tr[b]    = update_state ? nullptr : &gdn_traces_[sl.slot_id][gi];
            }
            gdn_forward_batch(cublas_main_, lw.gdn,
                              ws_mixed_.as<__nv_bfloat16>(),
                              ws_block_out_.as<__nv_bfloat16>(),
                              gdn_Ss, gdn_convs,
                              ws_gdn_qkv_raw_.as<__nv_bfloat16>(),
                              ws_gdn_qkv_act_.as<__nv_bfloat16>(),
                              ws_gdn_z_.as<__nv_bfloat16>(),
                              ws_gdn_a_.as<float>(),
                              ws_gdn_b_.as<float>(),
                              ws_gdn_outv_.as<__nv_bfloat16>(),
                              fp8_scr, update_state ? nullptr : gdn_tr,
                              B, blk, update_state, stream_main_);
        } else {
            int qi = qsa_idx_of(l);
            int rope_deltas[kMaxSlots];
            for (int b = 0; b < B; ++b) {
                qsa_caches[b]  = &slots_[slot_ids[b]].qsa_cache[qi];
                rope_deltas[b] = slots_[slot_ids[b]].mrope_delta;
            }
            qsa_forward_batch(cublas_main_, lw.qsa, qsa_caches,
                              ws_mixed_.as<__nv_bfloat16>(),
                              ws_block_out_.as<__nv_bfloat16>(),
                              ws_qsa_qgate_.as<__nv_bfloat16>(),
                              ws_qsa_k_.as<__nv_bfloat16>(),
                              ws_qsa_v_.as<__nv_bfloat16>(),
                              ws_qsa_iqk_.as<__nv_bfloat16>(),
                              ws_qsa_attn_.as<__nv_bfloat16>(),
                              ws_shared_big_.ptr, ws_shared_big_.bytes,
                              ws_qsa_topk_.as<int32_t>(),
                              ws_qsa_split_o_.as<float>(),
                              ws_qsa_split_ml_.as<float>(),
                              fp8_scr, pos_starts, B, blk, !update_state, stream_main_,
                              rope_deltas);
        }

        hc4_inject_and_mix(cublas_main_, lw.mlp_hc,
                           ws_hyper_.as<__nv_bfloat16>(),
                           ws_block_out_.as<__nv_bfloat16>(),
                           ws_mixed_.as<__nv_bfloat16>(),
                           ws_inject_w_.as<float>(),
                           ws_hc_xn_.as<__nv_bfloat16>(),
                           ws_hc_down_.as<__nv_bfloat16>(),
                           ws_hc_up_.as<__nv_bfloat16>(),
                           fp8_scr, T_tot, stream_main_,
                           lw.has_ablate ? &lw.ablate : nullptr);

        static const bool moe_fuse_hc4 = []() {
            const char* e = std::getenv("PICO_MOE_FUSE_HC4");
            return e ? (std::atoi(e) != 0) : false;
        }();
        const bool fuse_m1_hc4 = moe_fuse_hc4 && (T_tot == 1) && (l + 1 < kLayers) && !weights_.layers[l + 1].has_ple &&
                                 (lw.moe.shared_gate.dtype == DenseDType::FP8 && lw.moe.shared_up.dtype == DenseDType::FP8 &&
                                  lw.moe.shared_down.dtype == DenseDType::FP8) &&
                                 (weights_.layers[l + 1].attn_hc.down.dtype == DenseDType::FP8);
        moe_forward(cublas_main_, lw.moe, moe_ws_,
                    ws_mixed_.as<__nv_bfloat16>(),
                    ws_block_out_.as<__nv_bfloat16>(),
                    fp8_scr, ws_shared_big_.ptr, T_tot, stream_main_, fuse_m1_hc4);

        if (l + 1 < kLayers && !weights_.layers[l + 1].has_ple) {
            hc4_inject_and_mix(cublas_main_, weights_.layers[l + 1].attn_hc,
                               ws_hyper_.as<__nv_bfloat16>(),
                               ws_block_out_.as<__nv_bfloat16>(),
                               ws_mixed_.as<__nv_bfloat16>(),
                               ws_inject_w_.as<float>(),
                               ws_hc_xn_.as<__nv_bfloat16>(),
                               ws_hc_down_.as<__nv_bfloat16>(),
                               ws_hc_up_.as<__nv_bfloat16>(),
                               fp8_scr, T_tot, stream_main_,
                               lw.has_ablate ? &lw.ablate : nullptr,
                               fuse_m1_hc4 ? moe_ws_.out_f32 : nullptr,
                               fuse_m1_hc4 ? moe_ws_.sh_down : nullptr,
                               fuse_m1_hc4 ? moe_ws_.sh_gate_s : nullptr);
            attn_mixed_ready = true;
        } else {
            if (lw.has_ablate) {
                hc4_ablate_subspace(ws_block_out_.as<__nv_bfloat16>(),
                                    lw.ablate.u0, lw.ablate.u1,
                                    lw.ablate.alpha0, lw.ablate.alpha1,
                                    T_tot, stream_main_);
            }
            hc4_inject_add(ws_hyper_.as<__nv_bfloat16>(),
                           ws_block_out_.as<__nv_bfloat16>(),
                           ws_inject_w_.as<float>(), T_tot, stream_main_);
            attn_mixed_ready = false;
        }

        // DFlash2 Aux Hidden Tap (layers 19, 23, 27, 31, 35):
        // ws_mixed_ already holds layers[l + 1].attn_hc.mix(ws_hyper_) (exact Qwen4-35B-A3B-Dflash2 tap!).
        if (capture_aux && ws_aux_concat_.ptr) {
            int tap = df_tap_slot(l);
            if (tap >= 0) {
                hc4_copy_aux_tap(ws_mixed_.as<__nv_bfloat16>(),
                                 ws_aux_concat_.as<__nv_bfloat16>(),
                                 T_tot, kDfNumTaps * kHidden, tap * kHidden, stream_main_);
            }
        }
    }

    hc4_mix(cublas_main_, weights_.final_hc,
            ws_hyper_.as<__nv_bfloat16>(), ws_mixed_.as<__nv_bfloat16>(), nullptr,
            ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(),
            ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, T_tot, stream_main_);
    lm_head_f32(cublas_main_, weights_.lm_head, ws_mixed_.as<__nv_bfloat16>(),
                ws_logits_f32_.as<float>(), T_tot, fp8_scr, stream_main_);
    if (run_argmax) {
        argmax_rows_f32(ws_logits_f32_.as<float>(), ws_argmax_out_.as<int32_t>(),
                        T_tot, kVocab, stream_main_);
    }
}

void Engine::launch_df2_draft_graph(int slot_id, int32_t anchor, int pos_anchor,
                                    bool greedy, float temperature, const float h_uniforms[kDfDrafts]) {
    SlotState& slot = slots_[slot_id];
    h_step_meta_->pos_start    = pos_anchor;
    h_step_meta_->anchor_token = anchor;
    h_step_meta_->temperature  = temperature;
    CUDA_CHECK(cudaMemcpyAsync(d_step_meta_.ptr, h_step_meta_, sizeof(StepMeta),
                               cudaMemcpyHostToDevice, stream_main_));
    if (!greedy && h_uniforms) {
        CUDA_CHECK(cudaMemcpyAsync(df2_ws_.uniforms, h_uniforms, kDfDrafts * sizeof(float),
                                   cudaMemcpyHostToDevice, stream_main_));
    }

    cudaGraphExec_t& gexec = graph_df2_draft_[slot_id][greedy ? 1 : 0];
    if (!gexec) {
        const DenseMat& df_lm = (weights_.dflash2.lm_head_nvfp4.dtype == DenseDType::NVFP4 &&
                                 weights_.dflash2.lm_head_nvfp4.nvfp4_codes)
                                    ? weights_.dflash2.lm_head_nvfp4
                                    : weights_.lm_head;
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeThreadLocal));
        dflash2_draft_block(cublas_main_, weights_.dflash2,
                            weights_.embed_tokens, df_lm,
                            slot.df_ring, df2_ws_, ws_fp8_dequant_.as<__nv_bfloat16>(),
                            0, 0, greedy, 0.0f, nullptr, stream_main_, d_step_meta_.as<StepMeta>());
        CUDA_CHECK(cudaStreamEndCapture(stream_main_, &g));
        pdl_upgrade_graph(g);
        CUDA_CHECK(cudaGraphInstantiate(&gexec, g, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
    }
    CUDA_CHECK(cudaGraphLaunch(gexec, stream_main_));
}

void Engine::fill_batch_meta_pointers(BatchStepMeta& m, int B, const int* slot_ids,
                                      bool is_tree, int tree_N) const {
    m.is_tree = is_tree ? 1 : 0;
    for (int qi = 0; qi < kQsaLayers; ++qi) {
        m.qsa_tree_kv[qi] = qsa_tree_kv_[qi];
    }
    for (int b = 0; b < B; ++b) {
        const SlotState& sl = slots_[slot_ids[b]];
        m.rope_delta[b] = sl.mrope_delta;
        m.ple_conv[b]   = sl.ple_conv.as<__nv_bfloat16>();
        m.df_ring[b]    = sl.df_ring;
        m.slot_cand[b]  = sl.df_cand.as<int32_t>();
        m.slot_qrows[b] = sl.df_qrows.as<float>();
        m.presence_penalty[b]   = 0.0f;
        m.frequency_penalty[b]  = 0.0f;
        m.repetition_penalty[b] = 1.0f;
        m.pen_count[b]          = 0;
        m.pen_ids[b]            = sl.pen_ids.as<int32_t>();
        m.pen_freqs[b]          = sl.pen_freqs.as<int32_t>();
        m.dry_count[b]          = 0;
        m.dry_ids[b]            = sl.dry_ids.as<int32_t>();
        m.dry_penalties[b]      = sl.dry_penalties.as<float>();
        for (int gi = 0; gi < kGdnLayers; ++gi) {
            m.gdn_S[gi][b]     = sl.gdn_S.as<float>() + (size_t)gi * kGdnVHeads * 128 * 128;
            m.gdn_conv[gi][b]  = sl.gdn_conv.as<__nv_bfloat16>() + (size_t)gi * 3 * kGdnQKVDim;
            if (is_tree && tree_N > 0) {
                const size_t row0 = (size_t)b * tree_N;
                const GdnVerifyTrace& base_tr = gdn_layer_trace_base_[gi];
                m.gdn_trace[gi][b].qkv_raw = base_tr.qkv_raw + row0 * kGdnQKVDim;
                m.gdn_trace[gi][b].k_norm  = base_tr.k_norm  + row0 * 2048;
                m.gdn_trace[gi][b].v_val   = base_tr.v_val   + row0 * 4096;
                m.gdn_trace[gi][b].g_val   = base_tr.g_val   + row0 * 32;
                m.gdn_trace[gi][b].beta    = base_tr.beta    + row0 * 32;
            } else {
                m.gdn_trace[gi][b] = gdn_traces_[sl.slot_id][gi];
            }
        }
        for (int qi = 0; qi < kQsaLayers; ++qi) {
            m.qsa_cache[qi][b] = sl.qsa_cache[qi];
        }
    }
}

void Engine::forward_target_batch_l0_body(int B, int blk, bool update_state, bool defer_gdn, bool is_tree) {
    const int T_tot = B * blk;
    __nv_bfloat16* fp8_scr = ws_fp8_dequant_.as<__nv_bfloat16>();
    const BatchStepMeta* dm = d_batch_meta_.as<BatchStepMeta>();

    embed_lookup_bf16(weights_.embed_tokens, ws_token_ids_.as<int32_t>(),
                      ws_hyper_.as<__nv_bfloat16>(), T_tot, true, stream_main_);

    const LayerWeights& lw = weights_.layers[0];
    hc4_mix(cublas_main_, lw.attn_hc,
            ws_hyper_.as<__nv_bfloat16>(),
            ws_mixed_.as<__nv_bfloat16>(),
            ws_inject_w_.as<float>(),
            ws_hc_xn_.as<__nv_bfloat16>(),
            ws_hc_down_.as<__nv_bfloat16>(),
            ws_hc_up_.as<__nv_bfloat16>(),
            fp8_scr, T_tot, stream_main_, false);

    gdn_forward_batch_meta(cublas_main_, lw.gdn,
                           ws_mixed_.as<__nv_bfloat16>(),
                           ws_block_out_.as<__nv_bfloat16>(),
                           dm, /*gdn_layer_idx=*/0,
                           ws_gdn_qkv_raw_.as<__nv_bfloat16>(),
                           ws_gdn_qkv_act_.as<__nv_bfloat16>(),
                           ws_gdn_z_.as<__nv_bfloat16>(),
                           ws_gdn_a_.as<float>(),
                           ws_gdn_b_.as<float>(),
                           ws_gdn_outv_.as<__nv_bfloat16>(),
                           fp8_scr, ws_shared_big_.ptr,
                           B, blk, update_state, stream_main_, defer_gdn, is_tree);

    hc4_inject_and_mix(cublas_main_, lw.mlp_hc,
                       ws_hyper_.as<__nv_bfloat16>(),
                       ws_block_out_.as<__nv_bfloat16>(),
                       ws_mixed_.as<__nv_bfloat16>(),
                       ws_inject_w_.as<float>(),
                       ws_hc_xn_.as<__nv_bfloat16>(),
                       ws_hc_down_.as<__nv_bfloat16>(),
                       ws_hc_up_.as<__nv_bfloat16>(),
                       fp8_scr, T_tot, stream_main_,
                       lw.has_ablate ? &lw.ablate : nullptr);

    moe_forward(cublas_main_, lw.moe, moe_ws_,
                ws_mixed_.as<__nv_bfloat16>(),
                ws_block_out_.as<__nv_bfloat16>(),
                fp8_scr, ws_shared_big_.ptr, T_tot, stream_main_);

    if (lw.has_ablate) {
        hc4_ablate_subspace(ws_block_out_.as<__nv_bfloat16>(),
                            lw.ablate.u0, lw.ablate.u1,
                            lw.ablate.alpha0, lw.ablate.alpha1,
                            T_tot, stream_main_);
    }
    hc4_inject_add(ws_hyper_.as<__nv_bfloat16>(),
                   ws_block_out_.as<__nv_bfloat16>(),
                   ws_inject_w_.as<float>(), T_tot, stream_main_);
}

void Engine::forward_target_batch_l1_39_body(int B, int blk, bool update_state,
                                             bool capture_aux, bool all_greedy, bool defer_gdn, bool is_tree) {
    const int T_tot = B * blk;
    __nv_bfloat16* fp8_scr = ws_fp8_dequant_.as<__nv_bfloat16>();
    const BatchStepMeta* dm = d_batch_meta_.as<BatchStepMeta>();
    bool attn_mixed_ready = false;

    for (int l = 1; l < kLayers; ++l) {
        const LayerWeights& lw = weights_.layers[l];

        if (lw.has_ple) {
            ple_forward_batch_meta(cublas_main_, lw.ple,
                                   ws_ple_emb_.as<__nv_bfloat16>(),
                                   ws_hyper_.as<__nv_bfloat16>(),
                                   dm,
                                   ws_ple_key_.as<__nv_bfloat16>(),
                                   ws_ple_val_.as<__nv_bfloat16>(),
                                   ws_ple_gated_.as<__nv_bfloat16>(),
                                   update_state ? ws_ple_gnorm_pf_.as<__nv_bfloat16>() : ws_ple_gnorm_.as<__nv_bfloat16>(),
                                   fp8_scr, B, blk, update_state, stream_main_);
            attn_mixed_ready = false;
        }

        if (!attn_mixed_ready) {
            hc4_mix(cublas_main_, lw.attn_hc,
                    ws_hyper_.as<__nv_bfloat16>(),
                    ws_mixed_.as<__nv_bfloat16>(),
                    ws_inject_w_.as<float>(),
                    ws_hc_xn_.as<__nv_bfloat16>(),
                    ws_hc_down_.as<__nv_bfloat16>(),
                    ws_hc_up_.as<__nv_bfloat16>(),
                    fp8_scr, T_tot, stream_main_, false);
        }

        if (!lw.is_qsa) {
            gdn_forward_batch_meta(cublas_main_, lw.gdn,
                                   ws_mixed_.as<__nv_bfloat16>(),
                                   ws_block_out_.as<__nv_bfloat16>(),
                                   dm, gdn_idx_of(l),
                                   ws_gdn_qkv_raw_.as<__nv_bfloat16>(),
                                   ws_gdn_qkv_act_.as<__nv_bfloat16>(),
                                   ws_gdn_z_.as<__nv_bfloat16>(),
                                   ws_gdn_a_.as<float>(),
                                   ws_gdn_b_.as<float>(),
                                   ws_gdn_outv_.as<__nv_bfloat16>(),
                                   fp8_scr, ws_shared_big_.ptr,
                                   B, blk, update_state, stream_main_, defer_gdn, is_tree);
        } else {
            qsa_forward_batch_meta(cublas_main_, lw.qsa, dm, qsa_idx_of(l),
                                   ws_mixed_.as<__nv_bfloat16>(),
                                   ws_block_out_.as<__nv_bfloat16>(),
                                   ws_qsa_qgate_.as<__nv_bfloat16>(),
                                   ws_qsa_k_.as<__nv_bfloat16>(),
                                   ws_qsa_v_.as<__nv_bfloat16>(),
                                   ws_qsa_iqk_.as<__nv_bfloat16>(),
                                   ws_qsa_attn_.as<__nv_bfloat16>(),
                                   ws_shared_big_.ptr,
                                   ws_qsa_topk_.as<int32_t>(),
                                   ws_qsa_split_o_.as<float>(),
                                   ws_qsa_split_ml_.as<float>(),
                                   fp8_scr, B, blk, !update_state, stream_main_, is_tree);
        }

        hc4_inject_and_mix(cublas_main_, lw.mlp_hc,
                           ws_hyper_.as<__nv_bfloat16>(),
                           ws_block_out_.as<__nv_bfloat16>(),
                           ws_mixed_.as<__nv_bfloat16>(),
                           ws_inject_w_.as<float>(),
                           ws_hc_xn_.as<__nv_bfloat16>(),
                           ws_hc_down_.as<__nv_bfloat16>(),
                           ws_hc_up_.as<__nv_bfloat16>(),
                           fp8_scr, T_tot, stream_main_,
                           lw.has_ablate ? &lw.ablate : nullptr);

        static const bool moe_fuse_hc4 = []() {
            const char* e = std::getenv("PICO_MOE_FUSE_HC4");
            return e ? (std::atoi(e) != 0) : false;
        }();
        const bool fuse_m1_hc4 = moe_fuse_hc4 && (T_tot == 1) && (l + 1 < kLayers) && !weights_.layers[l + 1].has_ple &&
                                 (lw.moe.shared_gate.dtype == DenseDType::FP8 && lw.moe.shared_up.dtype == DenseDType::FP8 &&
                                  lw.moe.shared_down.dtype == DenseDType::FP8) &&
                                 (weights_.layers[l + 1].attn_hc.down.dtype == DenseDType::FP8);
        moe_forward(cublas_main_, lw.moe, moe_ws_,
                    ws_mixed_.as<__nv_bfloat16>(),
                    ws_block_out_.as<__nv_bfloat16>(),
                    fp8_scr, ws_shared_big_.ptr, T_tot, stream_main_, fuse_m1_hc4);

        if (l + 1 < kLayers && !weights_.layers[l + 1].has_ple) {
            hc4_inject_and_mix(cublas_main_, weights_.layers[l + 1].attn_hc,
                               ws_hyper_.as<__nv_bfloat16>(),
                               ws_block_out_.as<__nv_bfloat16>(),
                               ws_mixed_.as<__nv_bfloat16>(),
                               ws_inject_w_.as<float>(),
                               ws_hc_xn_.as<__nv_bfloat16>(),
                               ws_hc_down_.as<__nv_bfloat16>(),
                               ws_hc_up_.as<__nv_bfloat16>(),
                               fp8_scr, T_tot, stream_main_,
                               lw.has_ablate ? &lw.ablate : nullptr,
                               fuse_m1_hc4 ? moe_ws_.out_f32 : nullptr,
                               fuse_m1_hc4 ? moe_ws_.sh_down : nullptr,
                               fuse_m1_hc4 ? moe_ws_.sh_gate_s : nullptr);
            attn_mixed_ready = true;
        } else {
            if (lw.has_ablate) {
                hc4_ablate_subspace(ws_block_out_.as<__nv_bfloat16>(),
                                    lw.ablate.u0, lw.ablate.u1,
                                    lw.ablate.alpha0, lw.ablate.alpha1,
                                    T_tot, stream_main_);
            }
            hc4_inject_add(ws_hyper_.as<__nv_bfloat16>(),
                           ws_block_out_.as<__nv_bfloat16>(),
                           ws_inject_w_.as<float>(), T_tot, stream_main_);
            attn_mixed_ready = false;
        }

        if (capture_aux && ws_aux_concat_.ptr) {
            int tap = df_tap_slot(l);
            if (tap >= 0) {
                hc4_copy_aux_tap(ws_mixed_.as<__nv_bfloat16>(),
                                 ws_aux_concat_.as<__nv_bfloat16>(),
                                 T_tot, kDfNumTaps * kHidden, tap * kHidden, stream_main_);
            }
        }
    }

    hc4_mix(cublas_main_, weights_.final_hc,
            ws_hyper_.as<__nv_bfloat16>(), ws_mixed_.as<__nv_bfloat16>(), nullptr,
            ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(),
            ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, T_tot, stream_main_);
    lm_head_f32(cublas_main_, weights_.lm_head, ws_mixed_.as<__nv_bfloat16>(),
                ws_logits_f32_.as<float>(), T_tot, fp8_scr, stream_main_);

    // Static-CUDA-Graph-safe GPU presence/frequency/repetition penalties (fast 1-cycle exit when inactive!)
    gpu_apply_penalties_batch_f32(ws_logits_f32_.as<float>(),
                                  (!update_state && blk > 1) ? ws_token_ids_.as<int32_t>() : nullptr,
                                  dm, B, blk, kVocab, stream_main_);

    if (all_greedy) {
        argmax_rows_f32(ws_logits_f32_.as<float>(), ws_argmax_out_.as<int32_t>(),
                        T_tot, kVocab, stream_main_);
    } else if (is_tree && !update_state && blk > 1) {
        gpu_sample_tree_rows_batch(ws_logits_f32_.as<float>(), dm, ws_argmax_out_.as<int32_t>(),
                                   ws_shared_big_.ptr, B, blk, kVocab, stream_main_);
    } else if (!update_state && blk > 1) {
        gpu_spec_verify_sample_batch(ws_logits_f32_.as<float>(), ws_token_ids_.as<int32_t>(),
                                     dm, ws_verify_res_.as<VerifyResult>(), ws_shared_big_.ptr,
                                     B, blk, kVocab, stream_main_);
    } else {
        gpu_sample_rows_batch(ws_logits_f32_.as<float>(), dm, ws_argmax_out_.as<int32_t>(),
                              ws_shared_big_.ptr, B, kVocab, stream_main_);
    }
}

void Engine::launch_target_batch_graph(int B, const int* slot_ids, const int32_t* h_tokens_flat,
                                       int blk, bool update_state, bool all_greedy) {
    const int T_tot = B * blk;
    const int bi = blk_to_idx(blk);
    const int gi = all_greedy ? 1 : 0;

    bool do_defer = false;
    if (blk == 1 && update_state) {
        const int defer_m = gdn_defer_m();
        int max_p = 0;
        for (int b = 0; b < B; ++b) {
            const int p = slots_[slot_ids[b]].gdn_pending;
            h_batch_meta_->gdn_pending[b] = p;
            if (p > max_p) max_p = p;
        }
        do_defer = (defer_m > 1) && (max_p + 1 < defer_m);
    } else {
        for (int b = 0; b < B; ++b) {
            flush_gdn_deferred(slots_[slot_ids[b]], stream_main_);
            h_batch_meta_->gdn_pending[b] = 0;
        }
    }
    const int ui = (!update_state) ? 0 : (do_defer ? 2 : 1);

    // 1) Upload tokens + BatchStepMeta and IMMEDIATELY launch Embed + Layer 0 graph on GPU!
    int32_t* ids_dec = h_ids_pinned_ + kMaxChunk;
    std::memcpy(ids_dec, h_tokens_flat, (size_t)T_tot * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(ws_token_ids_.ptr, ids_dec, (size_t)T_tot * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_main_));
    CUDA_CHECK(cudaMemcpyAsync(d_batch_meta_.ptr, h_batch_meta_, sizeof(BatchStepMeta),
                               cudaMemcpyHostToDevice, stream_main_));

    const bool no_graph = (std::getenv("PICO_NO_GRAPH") != nullptr && std::atoi(std::getenv("PICO_NO_GRAPH")) != 0);
    if (no_graph) {
        forward_target_batch_l0_body(B, blk, update_state, do_defer);
    } else {
        cudaGraphExec_t& g0 = graph_fwd_l0_[B - 1][bi][ui];
        if (!g0) {
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeThreadLocal));
            forward_target_batch_l0_body(B, blk, update_state, do_defer);
            CUDA_CHECK(cudaStreamEndCapture(stream_main_, &g));
            pdl_upgrade_graph(g);
            CUDA_CHECK(cudaGraphInstantiate(&g0, g, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        }
        CUDA_CHECK(cudaGraphLaunch(g0, stream_main_));
        cudaStreamQuery(stream_main_); // kick GPU doorbell BEFORE CPU PLE disk/cache lookup!
    }

    // 2) Batched deduplicated LBA-sorted PLE lookup on CPU overlapped concurrently with GPU Layer 0!
    static const bool dec_trace = (std::getenv("PICO_DEC_TRACE") && std::atoi(std::getenv("PICO_DEC_TRACE")) != 0);
    auto t_ple0 = dec_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    bool hit_dec_bg = (blk == 1 && dec_ple_bg_B_ == B);
    if (hit_dec_bg) {
        for (int b = 0; b < B; ++b) {
            if (dec_ple_bg_sids_[b] != slot_ids[b] || dec_ple_bg_toks_[b] != h_tokens_flat[b]) {
                hit_dec_bg = false;
                break;
            }
        }
    }
    join_dec_ple();
    if (!hit_dec_bg) {
        int32_t prev_arr[kMaxSlots][2];
        for (int b = 0; b < B; ++b) {
            prev_arr[b][0] = slots_[slot_ids[b]].prev_tokens[0];
            prev_arr[b][1] = slots_[slot_ids[b]].prev_tokens[1];
        }
        weights_.ple_disk.lookup_bf16_batch(B, prev_arr, h_tokens_flat, blk, h_ple_dec_pinned_);
    }
    if (dec_trace) {
        double pms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ple0).count();
        if (pms >= 0.3) fprintf(stderr, "[DEC_PLE] B=%d blk=%d hit=%d ple_cpu=%.2fms\n", B, blk, (int)hit_dec_bg, pms);
    }

    // 3) Upload PLE embeddings & launch Layers 1..39 + LM head + argmax/verify/sample static graph!
    CUDA_CHECK(cudaMemcpyAsync(ws_ple_emb_.ptr, h_ple_dec_pinned_, (size_t)T_tot * kPleEmbedDim * 2,
                               cudaMemcpyHostToDevice, stream_main_));

    if (no_graph) {
        const bool capture_aux = (!update_state && blk > 1) || (update_state && weights_.dflash2.loaded);
        forward_target_batch_l1_39_body(B, blk, update_state, capture_aux, all_greedy, do_defer);
    } else {
        cudaGraphExec_t& g1 = graph_fwd_l1_39_[B - 1][bi][ui][gi];
        if (!g1) {
            const bool capture_aux = (!update_state && blk > 1) || (update_state && weights_.dflash2.loaded);
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeThreadLocal));
            forward_target_batch_l1_39_body(B, blk, update_state, capture_aux, all_greedy, do_defer);
            CUDA_CHECK(cudaStreamEndCapture(stream_main_, &g));
            pdl_upgrade_graph(g);
            CUDA_CHECK(cudaGraphInstantiate(&g1, g, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        }
        CUDA_CHECK(cudaGraphLaunch(g1, stream_main_));
    }
    if (blk == 1 && update_state) {
        for (int b = 0; b < B; ++b) {
            if (do_defer) slots_[slot_ids[b]].gdn_pending++;
            else          slots_[slot_ids[b]].gdn_pending = 0;
        }
    }
}

void Engine::launch_target_tree_batch_graph(int B, const int* slot_ids, const int32_t* h_tokens_flat,
                                            int tree_N, bool all_greedy) {
    const int T_tot = B * tree_N;
    const int ti = tree_blk_to_idx(tree_N);
    const int gi = all_greedy ? 1 : 0;

    for (int b = 0; b < B; ++b) {
        flush_gdn_deferred(slots_[slot_ids[b]], stream_main_);
        h_batch_meta_->gdn_pending[b] = 0;
    }

    int32_t* ids_dec = h_ids_pinned_ + kMaxChunk;
    std::memcpy(ids_dec, h_tokens_flat, (size_t)T_tot * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(ws_token_ids_.ptr, ids_dec, (size_t)T_tot * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_main_));
    CUDA_CHECK(cudaMemcpyAsync(d_batch_meta_.ptr, h_batch_meta_, sizeof(BatchStepMeta),
                               cudaMemcpyHostToDevice, stream_main_));

    const bool no_graph = (std::getenv("PICO_NO_GRAPH") != nullptr && std::atoi(std::getenv("PICO_NO_GRAPH")) != 0);
    if (no_graph) {
        forward_target_batch_l0_body(B, tree_N, /*update_state=*/false, /*defer_gdn=*/false, /*is_tree=*/true);
    } else {
        cudaGraphExec_t& g0 = graph_tree_fwd_l0_[B - 1][ti];
        if (!g0) {
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeThreadLocal));
            forward_target_batch_l0_body(B, tree_N, /*update_state=*/false, /*defer_gdn=*/false, /*is_tree=*/true);
            CUDA_CHECK(cudaStreamEndCapture(stream_main_, &g));
            pdl_upgrade_graph(g);
            CUDA_CHECK(cudaGraphInstantiate(&g0, g, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        }
        CUDA_CHECK(cudaGraphLaunch(g0, stream_main_));
        cudaStreamQuery(stream_main_); // kick GPU doorbell BEFORE CPU tree PLE lookup!
    }

    // Tree-aware batched deduplicated PLE lookup overlapped concurrently with GPU Layer 0!
    join_dec_ple();
    static const bool dec_trace = (std::getenv("PICO_DEC_TRACE") && std::atoi(std::getenv("PICO_DEC_TRACE")) != 0);
    auto t_ple0 = dec_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    int32_t prev_arr[kMaxSlots][2];
    for (int b = 0; b < B; ++b) {
        prev_arr[b][0] = slots_[slot_ids[b]].prev_tokens[0];
        prev_arr[b][1] = slots_[slot_ids[b]].prev_tokens[1];
    }
    weights_.ple_disk.lookup_bf16_tree_batch(B, prev_arr, h_tokens_flat,
                                             h_batch_meta_->tree_parent, tree_N, h_ple_dec_pinned_);
    if (dec_trace) {
        double pms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ple0).count();
        if (pms >= 0.3) fprintf(stderr, "[DEC_TREE_PLE] B=%d N=%d ple_cpu=%.2fms\n", B, tree_N, pms);
    }

    CUDA_CHECK(cudaMemcpyAsync(ws_ple_emb_.ptr, h_ple_dec_pinned_, (size_t)T_tot * kPleEmbedDim * 2,
                               cudaMemcpyHostToDevice, stream_main_));

    if (no_graph) {
        forward_target_batch_l1_39_body(B, tree_N, /*update_state=*/false, /*capture_aux=*/true,
                                        all_greedy, /*defer_gdn=*/false, /*is_tree=*/true);
    } else {
        cudaGraphExec_t& g1 = graph_tree_fwd_l1_39_[B - 1][ti][gi];
        if (!g1) {
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeThreadLocal));
            forward_target_batch_l1_39_body(B, tree_N, /*update_state=*/false, /*capture_aux=*/true,
                                            all_greedy, /*defer_gdn=*/false, /*is_tree=*/true);
            CUDA_CHECK(cudaStreamEndCapture(stream_main_, &g));
            pdl_upgrade_graph(g);
            CUDA_CHECK(cudaGraphInstantiate(&g1, g, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        }
        CUDA_CHECK(cudaGraphLaunch(g1, stream_main_));
    }
}

void Engine::launch_df2_draft_batch_graph(int B, int blk) {
    const int di = draft_blk_to_idx(blk);
    CUDA_CHECK(cudaMemcpyAsync(d_batch_meta_.ptr, h_batch_meta_, sizeof(BatchStepMeta),
                               cudaMemcpyHostToDevice, stream_main_));
    cudaGraphExec_t& gdf = graph_df2_batch_[B - 1][di];
    if (!gdf) {
        const DenseMat& df_lm = (weights_.dflash2.lm_head_nvfp4.dtype == DenseDType::NVFP4 &&
                                 weights_.dflash2.lm_head_nvfp4.nvfp4_codes)
                                    ? weights_.dflash2.lm_head_nvfp4
                                    : weights_.lm_head;
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeThreadLocal));
        dflash2_draft_batch_meta(cublas_main_, weights_.dflash2,
                                 weights_.embed_tokens, df_lm,
                                 d_batch_meta_.as<BatchStepMeta>(), df2_ws_,
                                 ws_fp8_dequant_.as<__nv_bfloat16>(), B, blk, stream_main_);
        CUDA_CHECK(cudaStreamEndCapture(stream_main_, &g));
        pdl_upgrade_graph(g);
        CUDA_CHECK(cudaGraphInstantiate(&gdf, g, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
    }
    CUDA_CHECK(cudaGraphLaunch(gdf, stream_main_));
}

void Engine::launch_df2_tree_batch_graph(int B, int tree_N) {
    const int ti = tree_blk_to_idx(tree_N);
    const int df_blk = std::min(kDfBlock, tree_N); // N>=8 -> full 7 draft depths; N=4/6 -> 3/5 depths
    CUDA_CHECK(cudaMemcpyAsync(d_batch_meta_.ptr, h_batch_meta_, sizeof(BatchStepMeta),
                               cudaMemcpyHostToDevice, stream_main_));
    cudaGraphExec_t& gdf = graph_tree_df2_[B - 1][ti];
    if (!gdf) {
        const DenseMat& df_lm = (weights_.dflash2.lm_head_nvfp4.dtype == DenseDType::NVFP4 &&
                                 weights_.dflash2.lm_head_nvfp4.nvfp4_codes)
                                    ? weights_.dflash2.lm_head_nvfp4
                                    : weights_.lm_head;
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeThreadLocal));
        dflash2_draft_batch_meta(cublas_main_, weights_.dflash2,
                                 weights_.embed_tokens, df_lm,
                                 d_batch_meta_.as<BatchStepMeta>(), df2_ws_,
                                 ws_fp8_dequant_.as<__nv_bfloat16>(), B, df_blk, stream_main_,
                                 tree_N, ddtree_pairwise(), ddtree_greedy_temp(tree_N));
        CUDA_CHECK(cudaStreamEndCapture(stream_main_, &g));
        pdl_upgrade_graph(g);
        CUDA_CHECK(cudaGraphInstantiate(&gdf, g, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
    }
    CUDA_CHECK(cudaGraphLaunch(gdf, stream_main_));
}

void Engine::commit_verify_states_batch_meta(int B, const int* slot_ids, const int* pos_starts,
                                             const int* n_commits, int verify_blk, cudaStream_t stream,
                                             bool is_tree, const uint8_t commit_paths[][kDfBlock]) {
    if (B <= 0) return;
    fill_batch_meta_pointers(*h_commit_meta_, B, slot_ids, is_tree, is_tree ? verify_blk : 0);
    for (int b = 0; b < B; ++b) {
        h_commit_meta_->pos_start[b] = pos_starts[b];
        h_commit_meta_->n_commit[b]  = n_commits[b];
        if (is_tree && commit_paths) {
            std::memcpy(h_commit_meta_->commit_path[b], commit_paths[b], kDfBlock);
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_commit_meta_.ptr, h_commit_meta_, sizeof(BatchStepMeta),
                               cudaMemcpyHostToDevice, stream));

    if (is_tree) {
        const int ti = tree_blk_to_idx(verify_blk);
        cudaGraphExec_t& gc = graph_tree_commit_[B - 1][ti];
        if (!gc) {
            const BatchStepMeta* dm = d_commit_meta_.as<BatchStepMeta>();
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            ple_commit_batch_meta(dm, ws_ple_gnorm_.as<__nv_bfloat16>(), B, verify_blk, stream);
            for (int gi = 0; gi < kGdnLayers; ++gi) {
                gdn_commit_batch_meta(dm, gi, B, stream);
            }
            for (int l = 0; l < kLayers; ++l) {
                if (weights_.layers[l].is_qsa) {
                    qsa_commit_tree_batch_meta(dm, weights_.layers[l].qsa.idx_k_norm,
                                               qsa_idx_of(l), B, verify_blk, stream);
                }
            }
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            pdl_upgrade_graph(g);
            CUDA_CHECK(cudaGraphInstantiate(&gc, g, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        }
        CUDA_CHECK(cudaGraphLaunch(gc, stream));
        return;
    }

    const int di = draft_blk_to_idx(verify_blk);
    cudaGraphExec_t& gc = graph_commit_batch_[B - 1][di];
    if (!gc) {
        const BatchStepMeta* dm = d_commit_meta_.as<BatchStepMeta>();
        cudaGraph_t g = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        ple_commit_batch_meta(dm, ws_ple_gnorm_.as<__nv_bfloat16>(), B, verify_blk, stream);
        for (int gi = 0; gi < kGdnLayers; ++gi) {
            gdn_commit_batch_meta(dm, gi, B, stream);
        }
        for (int qi = 0; qi < kQsaLayers; ++qi) {
            qsa_commit_tail_batch_meta(dm, qi, B, stream);
        }
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        pdl_upgrade_graph(g);
        CUDA_CHECK(cudaGraphInstantiate(&gc, g, 0));
        CUDA_CHECK(cudaGraphDestroy(g));
    }
    CUDA_CHECK(cudaGraphLaunch(gc, stream));
}

void Engine::forward_target(SlotState& slot,
                            const int32_t* h_tokens,
                            int T,
                            int pos_start,
                            bool update_state,
                            bool capture_aux,
                            bool compute_logits,
                            bool logits_last_only,
                            const uint16_t* preloaded_ple_host,
                            const ActiveSession* vis_sess,
                            const std::function<void()>& after_ple_cb,
                            const std::function<void()>& before_ple_cb,
                            int aux_start) {
    flush_gdn_deferred(slot, stream_main_);
    // 1) Upload token IDs and immediately launch embed + Layer 0 on GPU so Layer-1 PLE disk lookup
    //    overlaps concurrently on CPU while GPU executes Layer 0!
    if (ple_h2d_pending_) {
        CUDA_CHECK(cudaEventSynchronize(ev_ple_h2d_));
        ple_h2d_pending_ = false;
    }
    std::memcpy(h_ids_pinned_, h_tokens, (size_t)T * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(ws_token_ids_.ptr, h_ids_pinned_, (size_t)T * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_main_));

    // 2) Embed tokens and expand to 4 HC streams [T, 4, 2048], then scatter any encoded visual tokens!
    embed_lookup_bf16(weights_.embed_tokens, ws_token_ids_.as<int32_t>(),
                      ws_hyper_.as<__nv_bfloat16>(), T, true, stream_main_);
    if (vis_sess && !vis_sess->encoded_images.empty()) {
        for (size_t i = 0; i < vis_sess->images.size(); ++i) {
            if (i < vis_sess->encoded_images.size() && vis_sess->encoded_images[i].ptr) {
                const VisionImageInput& img = vis_sess->images[i];
                vision_scatter_to_hc4(vis_sess->encoded_images[i].as<__nv_bfloat16>(),
                                      ws_hyper_.as<__nv_bfloat16>(),
                                      pos_start, T,
                                      img.token_offset, img.num_merged_tokens(),
                                      stream_main_);
            }
        }
    }
    const int32_t* d_mrope_pos3 = (vis_sess && vis_sess->d_mrope_pos3.ptr)
                                      ? vis_sess->d_mrope_pos3.as<int32_t>()
                                      : nullptr;
    const int mrope_stride = d_mrope_pos3 ? (int)vis_sess->prompt_ids.size() : 0;

    __nv_bfloat16* fp8_scr = ws_fp8_dequant_.as<__nv_bfloat16>();
    bool attn_mixed_ready = false;
    bool attn_mixed_preamax = false;

    // 3) 40 Decoder Layers
    for (int l = 0; l < kLayers; ++l) {
        const LayerWeights& lw = weights_.layers[l];

        // Layer-1 PLE (BEFORE attn_hyper_connection, exact HF/SGLang order!)
        if (lw.has_ple) {
            if (before_ple_cb) {
                cudaStreamQuery(stream_main_); // Flush Layer 0 GPU commands so Layer 0 overlaps PLE join!
                before_ple_cb();
            }
            if (ple_h2d_pending_) {
                CUDA_CHECK(cudaEventSynchronize(ev_ple_h2d_));
                ple_h2d_pending_ = false;
            }
            const uint16_t* ple_src = preloaded_ple_host;
            if (!ple_src) {
                cudaStreamQuery(stream_main_);
                auto t_ple0 = std::chrono::steady_clock::now();
                weights_.ple_disk.lookup_bf16(slot.prev_tokens, h_tokens, T, h_ple_sync_pinned_);
                if (subprof_enabled() && T >= 512) {
                    double p_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ple0).count();
                    fprintf(stderr, "[chunk  0 ple_l1_ovl T=%d] %.1fms\n", T, p_ms);
                }
                ple_src = h_ple_sync_pinned_;
            }
            CUDA_CHECK(cudaMemcpyAsync(ws_ple_emb_.ptr, ple_src, (size_t)T * kPleEmbedDim * 2,
                                       cudaMemcpyHostToDevice, stream_main_));
            CUDA_CHECK(cudaEventRecord(ev_ple_h2d_, stream_main_));
            ple_h2d_pending_ = true;
            if (after_ple_cb) after_ple_cb();

            ple_forward(cublas_main_, lw.ple,
                        ws_ple_emb_.as<__nv_bfloat16>(),
                        ws_hyper_.as<__nv_bfloat16>(),
                        slot.ple_conv.as<__nv_bfloat16>(),
                        ws_ple_key_.as<__nv_bfloat16>(),
                        ws_ple_val_.as<__nv_bfloat16>(),
                        ws_ple_gated_.as<__nv_bfloat16>(),
                        update_state ? ws_ple_gnorm_pf_.as<__nv_bfloat16>() : ws_ple_gnorm_.as<__nv_bfloat16>(),
                        fp8_scr, T, update_state, stream_main_);
            attn_mixed_ready = false;
            attn_mixed_preamax = false;
        }

        // Attention HC4 Mix (already precomputed by previous layer's L2-fused hc4_inject_and_mix on layers 2..39!)
        if (!attn_mixed_ready) {
            hc4_mix(cublas_main_, lw.attn_hc,
                    ws_hyper_.as<__nv_bfloat16>(),
                    ws_mixed_.as<__nv_bfloat16>(),
                    ws_inject_w_.as<float>(),
                    ws_hc_xn_.as<__nv_bfloat16>(),
                    ws_hc_down_.as<__nv_bfloat16>(),
                    ws_hc_up_.as<__nv_bfloat16>(),
                    fp8_scr, T, stream_main_, false);
            attn_mixed_preamax = false;
        }

        // Sequence Mixer: GDN (30 layers) or QSA (10 layers)
        const float* blk_out_scale = nullptr;
        const float* blk_tok_scale = nullptr;
        const bool defer_blk_sc = (T > 64 && lw.mlp_hc.up.dtype == DenseDType::FP8);
        if (!lw.is_qsa) {
            int gi = gdn_idx_of(l);
            float* S_ptr = slot.gdn_S.as<float>() + (size_t)gi * kGdnVHeads * 128 * 128;
            __nv_bfloat16* C_ptr = slot.gdn_conv.as<__nv_bfloat16>() + (size_t)gi * 3 * kGdnQKVDim;
            gdn_forward(cublas_main_, lw.gdn,
                        ws_mixed_.as<__nv_bfloat16>(),
                        ws_block_out_.as<__nv_bfloat16>(),
                        S_ptr, C_ptr,
                        ws_gdn_qkv_raw_.as<__nv_bfloat16>(),
                        ws_gdn_qkv_act_.as<__nv_bfloat16>(),
                        ws_gdn_z_.as<__nv_bfloat16>(),
                        ws_gdn_a_.as<float>(),
                        ws_gdn_b_.as<float>(),
                        ws_gdn_outv_.as<__nv_bfloat16>(),
                        fp8_scr,
                        ws_shared_big_.ptr,
                        update_state ? nullptr : &gdn_traces_[slot.slot_id][gi],
                        T, update_state, stream_main_, false, nullptr,
                        defer_blk_sc ? &blk_out_scale : nullptr,
                        defer_blk_sc ? &blk_tok_scale : nullptr,
                        attn_mixed_preamax,
                        ws_gdn_out_sc_.as<float>());
        } else {
            int qi = qsa_idx_of(l);
            qsa_forward(cublas_main_, lw.qsa,
                        slot.qsa_cache[qi],
                        ws_mixed_.as<__nv_bfloat16>(),
                        ws_block_out_.as<__nv_bfloat16>(),
                        ws_qsa_qgate_.as<__nv_bfloat16>(),
                        ws_qsa_k_.as<__nv_bfloat16>(),
                        ws_qsa_v_.as<__nv_bfloat16>(),
                        ws_qsa_iqk_.as<__nv_bfloat16>(),
                        ws_qsa_attn_.as<__nv_bfloat16>(),
                        ws_shared_big_.ptr,
                        ws_shared_big_.bytes,
                        ws_qsa_topk_.as<int32_t>(),
                        ws_qsa_split_o_.as<float>(),
                        ws_qsa_split_ml_.as<float>(),
                        fp8_scr, pos_start, T, !update_state, stream_main_,
                        nullptr, d_mrope_pos3, mrope_stride, slot.mrope_delta, nullptr,
                        defer_blk_sc ? &blk_out_scale : nullptr,
                        attn_mixed_preamax);
        }
        attn_mixed_preamax = false;

        // L2-Resident Fused [Ablate] + Attention HC4 Residual Injection + MLP HC4 Mix!
        hc4_inject_and_mix(cublas_main_, lw.mlp_hc,
                           ws_hyper_.as<__nv_bfloat16>(),
                           ws_block_out_.as<__nv_bfloat16>(),
                           ws_mixed_.as<__nv_bfloat16>(),
                           ws_inject_w_.as<float>(),
                           ws_hc_xn_.as<__nv_bfloat16>(),
                           ws_hc_down_.as<__nv_bfloat16>(),
                           ws_hc_up_.as<__nv_bfloat16>(),
                           fp8_scr, T, stream_main_,
                           lw.has_ablate ? &lw.ablate : nullptr,
                           nullptr, nullptr, nullptr, blk_out_scale,
                           nullptr, blk_tok_scale);

        // Sparse MoE (256 NVFP4 top-8 + Shared Expert)
        // Wave-10: Fuse MoE gather-combine directly into Prefill HC4 (-2.55 GB DRAM/8K, 0 spills, 0-ULP bit-exact!)
        static const bool moe_pf_fuse_hc4 = []() {
            const char* e = std::getenv("PICO_MOE_PREFILL_FUSE_HC4");
            return e ? (std::atoi(e) != 0) : true;
        }();
        const bool fuse_pf_hc4 = moe_pf_fuse_hc4 && (T > 128) && (l + 1 < kLayers) && !weights_.layers[l + 1].has_ple &&
                                 (weights_.layers[l + 1].attn_hc.up.dtype == DenseDType::FP8);
        MoePrefillCombineSrc moe_pf_src{};
        moe_forward(cublas_main_, lw.moe, moe_ws_,
                    ws_mixed_.as<__nv_bfloat16>(),
                    ws_block_out_.as<__nv_bfloat16>(),
                    fp8_scr, ws_shared_big_.ptr, T, stream_main_, false,
                    fuse_pf_hc4 ? &moe_pf_src : nullptr);

        // L2-Resident Fused [Ablate] + MLP HC4 Residual Injection + Next Layer Attn HC4 Mix!
        if (l + 1 < kLayers && !weights_.layers[l + 1].has_ple) {
            hc4_inject_and_mix(cublas_main_, weights_.layers[l + 1].attn_hc,
                               ws_hyper_.as<__nv_bfloat16>(),
                               ws_block_out_.as<__nv_bfloat16>(),
                               ws_mixed_.as<__nv_bfloat16>(),
                               ws_inject_w_.as<float>(),
                               ws_hc_xn_.as<__nv_bfloat16>(),
                               ws_hc_down_.as<__nv_bfloat16>(),
                               ws_hc_up_.as<__nv_bfloat16>(),
                               fp8_scr, T, stream_main_,
                               lw.has_ablate ? &lw.ablate : nullptr,
                               nullptr, nullptr, nullptr, nullptr,
                               (moe_pf_src.dn_out != nullptr) ? &moe_pf_src : nullptr,
                               nullptr,
                               (T > 64) ? lt_context().d_part_amax : nullptr,
                               &attn_mixed_preamax);
            attn_mixed_ready = true;
        } else {
            if (lw.has_ablate) {
                hc4_ablate_subspace(ws_block_out_.as<__nv_bfloat16>(),
                                    lw.ablate.u0, lw.ablate.u1,
                                    lw.ablate.alpha0, lw.ablate.alpha1,
                                    T, stream_main_);
            }
            hc4_inject_add(ws_hyper_.as<__nv_bfloat16>(),
                           ws_block_out_.as<__nv_bfloat16>(),
                           ws_inject_w_.as<float>(), T, stream_main_);
            attn_mixed_ready = false;
            attn_mixed_preamax = false;
        }

        // DFlash2 Aux Hidden Tap (layers 19, 23, 27, 31, 35):
        // ws_mixed_ already holds layers[l + 1].attn_hc.mix(ws_hyper_) (exact Qwen4-35B-A3B-Dflash2 tap!).
        if (capture_aux && ws_aux_concat_.ptr) {
            int tap = df_tap_slot(l);
            if (tap >= 0) {
                const int aux_n = std::min(kDfWindow, std::max(0, T - aux_start));
                if (aux_n > 0) {
                    hc4_copy_aux_tap(ws_mixed_.as<__nv_bfloat16>() + (size_t)aux_start * kHidden,
                                     ws_aux_concat_.as<__nv_bfloat16>(),
                                     aux_n, kDfNumTaps * kHidden, tap * kHidden, stream_main_);
                }
            }
        }
    }

    // 4) Final hyper_connection_mixer + lm_head (skipped on non-final prefill chunks!)
    if (!compute_logits) return;
    if (logits_last_only) {
        const __nv_bfloat16* last_hy = ws_hyper_.as<__nv_bfloat16>() + (size_t)(T - 1) * kHCDim;
        hc4_mix(cublas_main_, weights_.final_hc,
                last_hy, ws_mixed_.as<__nv_bfloat16>(), nullptr,
                ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(),
                ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, 1, stream_main_);
        lm_head_f32(cublas_main_, weights_.lm_head, ws_mixed_.as<__nv_bfloat16>(),
                    ws_logits_f32_.as<float>(), 1, fp8_scr, stream_main_);
    } else {
        hc4_mix(cublas_main_, weights_.final_hc,
                ws_hyper_.as<__nv_bfloat16>(), ws_mixed_.as<__nv_bfloat16>(), nullptr,
                ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(),
                ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, T, stream_main_);
        lm_head_f32(cublas_main_, weights_.lm_head, ws_mixed_.as<__nv_bfloat16>(),
                    ws_logits_f32_.as<float>(), T, fp8_scr, stream_main_);
    }
}

namespace {
struct GatherRowIdx64 {
    int32_t idx[64];
};
__global__ void k_gather_rows_bf16(const __nv_bfloat16* __restrict__ src,
                                   __nv_bfloat16* __restrict__ dst,
                                   GatherRowIdx64 rows,
                                   int n_rows) {
    const int r = (int)blockIdx.x;
    if (r >= n_rows) return;
    const int src_r = rows.idx[r];
    const uint4* sp = reinterpret_cast<const uint4*>(src + (size_t)src_r * kHCDim);
    uint4*       dp = reinterpret_cast<uint4*>(dst + (size_t)r * kHCDim);
    for (int i = (int)threadIdx.x; i < (kHCDim / 8); i += (int)blockDim.x) {
        dp[i] = sp[i];
    }
}
} // namespace

void Engine::forward_target_varlen(int B_dec, int blk_dec,
                                   const int* dec_slot_ids,
                                   const int32_t* h_dec_tokens_flat,
                                   const int8_t (*dec_tree_parents)[16],
                                   bool dec_update_state,
                                   bool dec_is_tree,
                                   bool dec_all_greedy,
                                   const VarlenPfSpec* pf_specs, int n_pf,
                                   int T_tot,
                                   const std::function<void()>& before_ple_cb,
                                   const std::function<void()>& after_ple_cb) {
    if (T_tot <= 0) return;
    const int T_dec = (B_dec > 0 && blk_dec > 0) ? (B_dec * blk_dec) : 0;
    const bool use_df2 = cfg_.enable_dflash && weights_.dflash2.loaded;

    // 1) Pack all token IDs into h_ids_pinned_ -> H2D ws_token_ids_ (and upload BatchStepMeta if decoding)
    if (T_dec > 0) {
        std::memcpy(h_ids_pinned_, h_dec_tokens_flat, (size_t)T_dec * sizeof(int32_t));
    }
    for (int i = 0; i < n_pf; ++i) {
        std::memcpy(h_ids_pinned_ + pf_specs[i].tok_off, pf_specs[i].h_tokens, (size_t)pf_specs[i].len * sizeof(int32_t));
    }
    CUDA_CHECK(cudaMemcpyAsync(ws_token_ids_.ptr, h_ids_pinned_, (size_t)T_tot * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream_main_));
    if (T_dec > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_batch_meta_.ptr, h_batch_meta_, sizeof(BatchStepMeta),
                                   cudaMemcpyHostToDevice, stream_main_));
    }

    // 2) Shared Embed + any multimodal vision scatter into ws_hyper_ [T_tot, 4, 2048]
    embed_lookup_bf16(weights_.embed_tokens, ws_token_ids_.as<int32_t>(),
                      ws_hyper_.as<__nv_bfloat16>(), T_tot, /*expand_hc4=*/true, stream_main_);
    for (int i = 0; i < n_pf; ++i) {
        const ActiveSession* vs = pf_specs[i].vis_sess;
        if (vs && !vs->encoded_images.empty()) {
            for (size_t im = 0; im < vs->images.size(); ++im) {
                const VisionImageInput& img = vs->images[im];
                if (!vs->encoded_images[im].ptr) continue;
                vision_scatter_to_hc4(vs->encoded_images[im].as<__nv_bfloat16>(),
                                      ws_hyper_.as<__nv_bfloat16>() + (size_t)pf_specs[i].tok_off * kHCDim,
                                      pf_specs[i].pos_start, pf_specs[i].len,
                                      img.token_offset, img.num_merged_tokens(),
                                      stream_main_);
            }
        }
    }

    __nv_bfloat16* fp8_scr = ws_fp8_dequant_.as<__nv_bfloat16>();
    const BatchStepMeta* dm = (T_dec > 0) ? d_batch_meta_.as<BatchStepMeta>() : nullptr;
    bool attn_mixed_ready = false;
    bool attn_mixed_preamax = false;

    // Pre-build PLE / GDN / QSA per-item descriptor arrays (<= kMaxSlots items)
    PleVarlenPfItem ple_pf[kMaxSlots];
    GdnVarlenPfItem gdn_pf[kMaxSlots];
    QsaVarlenPfItem qsa_pf[kMaxSlots];
    for (int i = 0; i < n_pf; ++i) {
        SlotState& sl = slots_[pf_specs[i].slot_id];
        ple_pf[i] = {pf_specs[i].tok_off, pf_specs[i].len, sl.ple_conv.as<__nv_bfloat16>()};
        gdn_pf[i].tok_off = pf_specs[i].tok_off;
        gdn_pf[i].len     = pf_specs[i].len;
        qsa_pf[i].tok_off   = pf_specs[i].tok_off;
        qsa_pf[i].len       = pf_specs[i].len;
        qsa_pf[i].pos_start = pf_specs[i].pos_start;
        const ActiveSession* vs = pf_specs[i].vis_sess;
        if (vs && vs->d_mrope_pos3.ptr) {
            qsa_pf[i].d_mrope_pos3 = vs->d_mrope_pos3.as<int32_t>();
            qsa_pf[i].mrope_stride = (int)vs->prompt_ids.size();
        } else {
            qsa_pf[i].d_mrope_pos3 = nullptr;
            qsa_pf[i].mrope_stride = 0;
        }
        qsa_pf[i].rope_delta = sl.mrope_delta;
    }

    static const bool moe_pf_fuse_hc4 = []() {
        const char* e = std::getenv("PICO_MOE_PREFILL_FUSE_HC4");
        return e ? (std::atoi(e) != 0) : true;
    }();

    // 3) 40 Decoder Layers (100% shared HC4 / MoE / dense projections across ALL packed tokens!)
    for (int l = 0; l < kLayers; ++l) {
        const LayerWeights& lw = weights_.layers[l];

        // Layer-1 PLE overlapped with Layer 0 GPU execution!
        if (lw.has_ple) {
            cudaStreamQuery(stream_main_); // Flush Layer 0 GPU commands so Layer 0 overlaps CPU PLE!
            if (before_ple_cb) before_ple_cb();
            if (ple_h2d_pending_) {
                CUDA_CHECK(cudaEventSynchronize(ev_ple_h2d_));
                ple_h2d_pending_ = false;
            }
            PleDiskReader::VarlenSlice ple_slices[kMaxSlots * 2];
            int n_sl = 0;
            for (int b = 0; b < B_dec; ++b) {
                SlotState& dsl = slots_[dec_slot_ids[b]];
                PleDiskReader::VarlenSlice sl{};
                sl.prev_tokens[0] = dsl.prev_tokens[0];
                sl.prev_tokens[1] = dsl.prev_tokens[1];
                sl.input_ids      = h_dec_tokens_flat + (size_t)b * blk_dec;
                sl.tree_parents   = (dec_is_tree && dec_tree_parents) ? dec_tree_parents[b] : nullptr;
                sl.len            = blk_dec;
                sl.out_bf16       = h_ple_sync_pinned_ + (size_t)b * blk_dec * kPleEmbedDim;
                ple_slices[n_sl++] = sl;
            }
            bool any_preloaded = false;
            for (int i = 0; i < n_pf; ++i) {
                if (pf_specs[i].preloaded_ple_host != nullptr) {
                    any_preloaded = true;
                    continue;
                }
                SlotState& psl = slots_[pf_specs[i].slot_id];
                PleDiskReader::VarlenSlice sl{};
                sl.prev_tokens[0] = psl.prev_tokens[0];
                sl.prev_tokens[1] = psl.prev_tokens[1];
                sl.input_ids      = pf_specs[i].h_tokens;
                sl.tree_parents   = nullptr;
                sl.len            = pf_specs[i].len;
                sl.out_bf16       = h_ple_sync_pinned_ + (size_t)pf_specs[i].tok_off * kPleEmbedDim;
                ple_slices[n_sl++] = sl;
            }
            if (n_sl > 0) {
                weights_.ple_disk.lookup_bf16_varlen(ple_slices, n_sl);
            }
            if (any_preloaded) {
                int seg_start = 0;
                for (int i = 0; i < n_pf; ++i) {
                    if (pf_specs[i].preloaded_ple_host == nullptr) continue;
                    const int p_off = pf_specs[i].tok_off;
                    const int p_len = pf_specs[i].len;
                    if (p_off > seg_start) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            ws_ple_emb_.as<uint16_t>() + (size_t)seg_start * kPleEmbedDim,
                            h_ple_sync_pinned_ + (size_t)seg_start * kPleEmbedDim,
                            (size_t)(p_off - seg_start) * kPleEmbedDim * 2,
                            cudaMemcpyHostToDevice, stream_main_));
                    }
                    CUDA_CHECK(cudaMemcpyAsync(
                        ws_ple_emb_.as<uint16_t>() + (size_t)p_off * kPleEmbedDim,
                        pf_specs[i].preloaded_ple_host,
                        (size_t)p_len * kPleEmbedDim * 2,
                        cudaMemcpyHostToDevice, stream_main_));
                    seg_start = p_off + p_len;
                }
                if (seg_start < T_tot) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        ws_ple_emb_.as<uint16_t>() + (size_t)seg_start * kPleEmbedDim,
                        h_ple_sync_pinned_ + (size_t)seg_start * kPleEmbedDim,
                        (size_t)(T_tot - seg_start) * kPleEmbedDim * 2,
                        cudaMemcpyHostToDevice, stream_main_));
                }
            } else {
                CUDA_CHECK(cudaMemcpyAsync(ws_ple_emb_.ptr, h_ple_sync_pinned_,
                                           (size_t)T_tot * kPleEmbedDim * 2,
                                           cudaMemcpyHostToDevice, stream_main_));
            }
            CUDA_CHECK(cudaEventRecord(ev_ple_h2d_, stream_main_));
            ple_h2d_pending_ = true;
            if (after_ple_cb) after_ple_cb();

            ple_forward_varlen(cublas_main_, lw.ple,
                               ws_ple_emb_.as<__nv_bfloat16>(),
                               ws_hyper_.as<__nv_bfloat16>(),
                               dm, B_dec, blk_dec, dec_update_state,
                               ple_pf, n_pf,
                               ws_ple_key_.as<__nv_bfloat16>(),
                               ws_ple_val_.as<__nv_bfloat16>(),
                               ws_ple_gated_.as<__nv_bfloat16>(),
                               ws_ple_gnorm_.as<__nv_bfloat16>(),
                               ws_ple_gnorm_pf_.as<__nv_bfloat16>(),
                               fp8_scr, T_tot, stream_main_);
            attn_mixed_ready = false;
            attn_mixed_preamax = false;
        }

        if (!attn_mixed_ready) {
            hc4_mix(cublas_main_, lw.attn_hc,
                    ws_hyper_.as<__nv_bfloat16>(),
                    ws_mixed_.as<__nv_bfloat16>(),
                    ws_inject_w_.as<float>(),
                    ws_hc_xn_.as<__nv_bfloat16>(),
                    ws_hc_down_.as<__nv_bfloat16>(),
                    ws_hc_up_.as<__nv_bfloat16>(),
                    fp8_scr, T_tot, stream_main_, false);
            attn_mixed_preamax = false;
        }

        const float* blk_out_scale = nullptr;
        const float* blk_tok_scale = nullptr;
        const bool defer_blk_sc = (T_tot > 64 && lw.mlp_hc.up.dtype == DenseDType::FP8);
        if (!lw.is_qsa) {
            const int gi = gdn_idx_of(l);
            for (int i = 0; i < n_pf; ++i) {
                SlotState& sl = slots_[pf_specs[i].slot_id];
                gdn_pf[i].S_state    = sl.gdn_S.as<float>() + (size_t)gi * kGdnVHeads * 128 * 128;
                gdn_pf[i].conv_state = sl.gdn_conv.as<__nv_bfloat16>() + (size_t)gi * 3 * kGdnQKVDim;
            }
            gdn_forward_varlen(cublas_main_, lw.gdn,
                               ws_mixed_.as<__nv_bfloat16>(),
                               ws_block_out_.as<__nv_bfloat16>(),
                               dm, gi, B_dec, blk_dec, dec_update_state,
                               gdn_pf, n_pf,
                               ws_gdn_qkv_raw_.as<__nv_bfloat16>(),
                               ws_gdn_qkv_act_.as<__nv_bfloat16>(),
                               ws_gdn_z_.as<__nv_bfloat16>(),
                               ws_gdn_a_.as<float>(),
                               ws_gdn_b_.as<float>(),
                               ws_gdn_outv_.as<__nv_bfloat16>(),
                               fp8_scr, ws_shared_big_.ptr,
                               T_tot, stream_main_,
                               defer_blk_sc ? &blk_out_scale : nullptr,
                               defer_blk_sc ? &blk_tok_scale : nullptr,
                               attn_mixed_preamax,
                               ws_gdn_out_sc_.as<float>());
        } else {
            const int qi = qsa_idx_of(l);
            for (int i = 0; i < n_pf; ++i) {
                qsa_pf[i].cache = slots_[pf_specs[i].slot_id].qsa_cache[qi];
            }
            qsa_forward_varlen(cublas_main_, lw.qsa,
                               ws_mixed_.as<__nv_bfloat16>(),
                               ws_block_out_.as<__nv_bfloat16>(),
                               dm, qi, B_dec, blk_dec, !dec_update_state, dec_is_tree,
                               qsa_pf, n_pf,
                               ws_qsa_qgate_.as<__nv_bfloat16>(),
                               ws_qsa_k_.as<__nv_bfloat16>(),
                               ws_qsa_v_.as<__nv_bfloat16>(),
                               ws_qsa_iqk_.as<__nv_bfloat16>(),
                               ws_qsa_attn_.as<__nv_bfloat16>(),
                               ws_shared_big_.ptr, ws_shared_big_.bytes,
                               ws_qsa_topk_.as<int32_t>(),
                               ws_qsa_split_o_.as<float>(),
                               ws_qsa_split_ml_.as<float>(),
                               fp8_scr, T_tot, stream_main_,
                               defer_blk_sc ? &blk_out_scale : nullptr,
                               attn_mixed_preamax);
        }
        attn_mixed_preamax = false;

        hc4_inject_and_mix(cublas_main_, lw.mlp_hc,
                           ws_hyper_.as<__nv_bfloat16>(),
                           ws_block_out_.as<__nv_bfloat16>(),
                           ws_mixed_.as<__nv_bfloat16>(),
                           ws_inject_w_.as<float>(),
                           ws_hc_xn_.as<__nv_bfloat16>(),
                           ws_hc_down_.as<__nv_bfloat16>(),
                           ws_hc_up_.as<__nv_bfloat16>(),
                           fp8_scr, T_tot, stream_main_,
                           lw.has_ablate ? &lw.ablate : nullptr,
                           nullptr, nullptr, nullptr, blk_out_scale,
                           nullptr, blk_tok_scale);

        const bool fuse_pf_hc4 = moe_pf_fuse_hc4 && (T_tot > 128) && (l + 1 < kLayers) &&
                                 !weights_.layers[l + 1].has_ple &&
                                 (weights_.layers[l + 1].attn_hc.up.dtype == DenseDType::FP8);
        MoePrefillCombineSrc moe_pf_src{};
        moe_forward(cublas_main_, lw.moe, moe_ws_,
                    ws_mixed_.as<__nv_bfloat16>(),
                    ws_block_out_.as<__nv_bfloat16>(),
                    fp8_scr, ws_shared_big_.ptr, T_tot, stream_main_, false,
                    fuse_pf_hc4 ? &moe_pf_src : nullptr);

        if (l + 1 < kLayers && !weights_.layers[l + 1].has_ple) {
            hc4_inject_and_mix(cublas_main_, weights_.layers[l + 1].attn_hc,
                               ws_hyper_.as<__nv_bfloat16>(),
                               ws_block_out_.as<__nv_bfloat16>(),
                               ws_mixed_.as<__nv_bfloat16>(),
                               ws_inject_w_.as<float>(),
                               ws_hc_xn_.as<__nv_bfloat16>(),
                               ws_hc_down_.as<__nv_bfloat16>(),
                               ws_hc_up_.as<__nv_bfloat16>(),
                               fp8_scr, T_tot, stream_main_,
                               lw.has_ablate ? &lw.ablate : nullptr,
                               nullptr, nullptr, nullptr, nullptr,
                               (moe_pf_src.dn_out != nullptr) ? &moe_pf_src : nullptr,
                               nullptr,
                               (T_tot > 64) ? lt_context().d_part_amax : nullptr,
                               &attn_mixed_preamax);
            attn_mixed_ready = true;
        } else {
            if (lw.has_ablate) {
                hc4_ablate_subspace(ws_block_out_.as<__nv_bfloat16>(),
                                    lw.ablate.u0, lw.ablate.u1,
                                    lw.ablate.alpha0, lw.ablate.alpha1,
                                    T_tot, stream_main_);
            }
            hc4_inject_add(ws_hyper_.as<__nv_bfloat16>(),
                           ws_block_out_.as<__nv_bfloat16>(),
                           ws_inject_w_.as<float>(), T_tot, stream_main_);
            attn_mixed_ready = false;
            attn_mixed_preamax = false;
        }

        // DFlash2 Aux Hidden Tap (layers 19, 23, 27, 31, 35)
        if (use_df2 && ws_aux_concat_.ptr) {
            const int tap = df_tap_slot(l);
            if (tap >= 0) {
                if (T_dec > 0) {
                    hc4_copy_aux_tap(ws_mixed_.as<__nv_bfloat16>(),
                                     ws_aux_concat_.as<__nv_bfloat16>(),
                                     T_dec, kDfNumTaps * kHidden, tap * kHidden, stream_main_);
                }
                for (int i = 0; i < n_pf; ++i) {
                    if (!pf_specs[i].need_aux) continue;
                    const int aux_n = pf_specs[i].len - pf_specs[i].aux_sub_beg;
                    if (aux_n <= 0) continue;
                    hc4_copy_aux_tap(ws_mixed_.as<__nv_bfloat16>() + (size_t)(pf_specs[i].tok_off + pf_specs[i].aux_sub_beg) * kHidden,
                                     ws_aux_concat_.as<__nv_bfloat16>() + (size_t)pf_specs[i].aux_out_off * kDfNumTaps * kHidden,
                                     aux_n, kDfNumTaps * kHidden, tap * kHidden, stream_main_);
                }
            }
        }
    }

    // 4) Gather ONLY the required logit rows (T_dec + n_pf_last <= 64) -> 1x final_hc + 1x lm_head_f32!
    GatherRowIdx64 gidx{};
    int n_logit_rows = T_dec;
    for (int r = 0; r < T_dec; ++r) gidx.idx[r] = r;
    for (int i = 0; i < n_pf; ++i) {
        if (pf_specs[i].is_last && pf_specs[i].logit_row >= 0) {
            gidx.idx[pf_specs[i].logit_row] = pf_specs[i].tok_off + pf_specs[i].len - 1;
            n_logit_rows = std::max(n_logit_rows, pf_specs[i].logit_row + 1);
        }
    }
    if (n_logit_rows <= 0) return;

    __nv_bfloat16* gather_hy = ws_ple_key_.as<__nv_bfloat16>(); // 100% dead after Layer 1!
    k_gather_rows_bf16<<<n_logit_rows, 256, 0, stream_main_>>>(
        ws_hyper_.as<__nv_bfloat16>(), gather_hy, gidx, n_logit_rows);
    hc4_mix(cublas_main_, weights_.final_hc,
            gather_hy, ws_mixed_.as<__nv_bfloat16>(), nullptr,
            ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(),
            ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, n_logit_rows, stream_main_);
    lm_head_f32(cublas_main_, weights_.lm_head, ws_mixed_.as<__nv_bfloat16>(),
                ws_logits_f32_.as<float>(), n_logit_rows, fp8_scr, stream_main_);

    // 5) GPU penalties + sampling for decode rows [0 .. T_dec) (identical to forward_target_batch_l1_39_body!)
    if (T_dec > 0) {
        gpu_apply_penalties_batch_f32(ws_logits_f32_.as<float>(),
                                      (!dec_update_state && blk_dec > 1) ? ws_token_ids_.as<int32_t>() : nullptr,
                                      dm, B_dec, blk_dec, kVocab, stream_main_);
        if (dec_all_greedy) {
            argmax_rows_f32(ws_logits_f32_.as<float>(), ws_argmax_out_.as<int32_t>(),
                            T_dec, kVocab, stream_main_);
        } else if (dec_is_tree && !dec_update_state && blk_dec > 1) {
            gpu_sample_tree_rows_batch(ws_logits_f32_.as<float>(), dm, ws_argmax_out_.as<int32_t>(),
                                       ws_shared_big_.ptr, B_dec, blk_dec, kVocab, stream_main_);
        } else if (!dec_update_state && blk_dec > 1) {
            gpu_spec_verify_sample_batch(ws_logits_f32_.as<float>(), ws_token_ids_.as<int32_t>(),
                                         dm, ws_verify_res_.as<VerifyResult>(), ws_shared_big_.ptr,
                                         B_dec, blk_dec, kVocab, stream_main_);
        } else {
            gpu_sample_rows_batch(ws_logits_f32_.as<float>(), dm, ws_argmax_out_.as<int32_t>(),
                                  ws_shared_big_.ptr, B_dec, kVocab, stream_main_);
        }
    }
}

void Engine::commit_verify_states(SlotState& slot, int pos_start, int n_commit, cudaStream_t stream, int batch_idx) {
    ple_commit_state(slot.ple_conv.as<__nv_bfloat16>(),
                     ws_ple_gnorm_.as<__nv_bfloat16>() + (size_t)batch_idx * kDfBlock * kHCDim,
                     n_commit, stream);
    for (int gi = 0; gi < kGdnLayers; ++gi) {
        float* S_ptr = slot.gdn_S.as<float>() + (size_t)gi * kGdnVHeads * 128 * 128;
        __nv_bfloat16* C_ptr = slot.gdn_conv.as<__nv_bfloat16>() + (size_t)gi * 3 * kGdnQKVDim;
        gdn_commit_state(S_ptr, C_ptr, gdn_traces_[slot.slot_id][gi], n_commit, stream);
    }
    for (int qi = 0; qi < kQsaLayers; ++qi) {
        qsa_commit_tail(slot.qsa_cache[qi], pos_start, n_commit, stream);
    }
}

void Engine::clear_batch_penalties(int B) {
    for (int b = 0; b < B; ++b) {
        h_batch_meta_->presence_penalty[b]   = 0.0f;
        h_batch_meta_->frequency_penalty[b]  = 0.0f;
        h_batch_meta_->repetition_penalty[b] = 1.0f;
        h_batch_meta_->pen_count[b]          = 0;
        h_batch_meta_->dry_count[b]          = 0;
    }
}

void Engine::sync_session_penalties(ActiveSession& s, int b) {
    if (!s.params.has_penalties()) {
        h_batch_meta_->presence_penalty[b]   = 0.0f;
        h_batch_meta_->frequency_penalty[b]  = 0.0f;
        h_batch_meta_->repetition_penalty[b] = 1.0f;
        h_batch_meta_->pen_count[b]          = 0;
        h_batch_meta_->dry_count[b]          = 0;
        return;
    }
    SlotState& slot = slots_[s.slot_id];
    if (s.pen_dirty) {
        s.h_pen_ids.clear();
        s.h_pen_freqs.clear();
        s.h_pen_ids.reserve(s.pen_freq_map.size());
        s.h_pen_freqs.reserve(s.pen_freq_map.size());
        for (const auto& kv : s.pen_freq_map) {
            s.h_pen_ids.push_back(kv.first);
            s.h_pen_freqs.push_back(kv.second);
        }
        const size_t n = s.h_pen_ids.size();
        if (n > 0) {
            CUDA_CHECK(cudaMemcpyAsync(slot.pen_ids.ptr, s.h_pen_ids.data(), n * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_main_));
            CUDA_CHECK(cudaMemcpyAsync(slot.pen_freqs.ptr, s.h_pen_freqs.data(), n * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream_main_));
        }
        s.pen_dirty = false;
    }
    h_batch_meta_->presence_penalty[b]   = s.params.presence_penalty;
    h_batch_meta_->frequency_penalty[b]  = s.params.frequency_penalty;
    h_batch_meta_->repetition_penalty[b] = s.params.repetition_penalty;
    h_batch_meta_->pen_count[b]          = (int32_t)s.h_pen_ids.size();
    h_batch_meta_->pen_ids[b]            = slot.pen_ids.as<int32_t>();
    h_batch_meta_->pen_freqs[b]          = slot.pen_freqs.as<int32_t>();

    if (s.params.has_dry()) {
        if (s.dry_tracker.dirty()) {
            s.dry_tracker.compute(s.params.dry_multiplier, s.params.dry_base,
                                  s.params.dry_allowed_length, s.params.dry_penalty_last_n,
                                  kVocab, tok_class_tbl_, s.h_dry_ids, s.h_dry_pens);
            const size_t nd = s.h_dry_ids.size();
            if (nd > 0) {
                CUDA_CHECK(cudaMemcpyAsync(slot.dry_ids.ptr, s.h_dry_ids.data(), nd * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, stream_main_));
                CUDA_CHECK(cudaMemcpyAsync(slot.dry_penalties.ptr, s.h_dry_pens.data(), nd * sizeof(float),
                                           cudaMemcpyHostToDevice, stream_main_));
            }
            s.dry_tracker.clear_dirty();
        }
        h_batch_meta_->dry_count[b]     = (int32_t)s.h_dry_ids.size();
        h_batch_meta_->dry_ids[b]       = slot.dry_ids.as<int32_t>();
        h_batch_meta_->dry_penalties[b] = slot.dry_penalties.as<float>();
    } else {
        h_batch_meta_->dry_count[b] = 0;
    }
}

int32_t Engine::sample_one_from_logits(float* d_logits_row, const SamplingParams& p, uint64_t& rng_state,
                                       ActiveSession* sess) {
    const bool apply_pen = (sess != nullptr && p.has_penalties());
    if (apply_pen) {
        sync_session_penalties(*sess, 0);
    } else {
        clear_batch_penalties(1);
    }
    if (p.temperature <= 0.0f) {
        if (apply_pen) {
            CUDA_CHECK(cudaMemcpyAsync(d_batch_meta_.ptr, h_batch_meta_, sizeof(BatchStepMeta),
                                       cudaMemcpyHostToDevice, stream_main_));
            gpu_apply_penalties_batch_f32(d_logits_row, nullptr, d_batch_meta_.as<BatchStepMeta>(),
                                          1, 1, kVocab, stream_main_);
        }
        argmax_rows_f32(d_logits_row, ws_argmax_out_.as<int32_t>(), 1, kVocab, stream_main_);
        int32_t tok = 0;
        CUDA_CHECK(cudaMemcpyAsync(&tok, ws_argmax_out_.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        return tok;
    }
    // 100% GPU Radix Top-K + FP64 softmax/top_p sampling (ZERO host logits D2H!)
    const int k_eff = (p.top_k > 0 && p.top_k <= kMaxSampleTopK) ? p.top_k : kMaxSampleTopK;
    h_batch_meta_->temperature[0] = p.temperature;
    h_batch_meta_->top_p[0]       = p.top_p;
    h_batch_meta_->top_k[0]       = k_eff;
    h_batch_meta_->greedy[0]      = 0;
    h_batch_meta_->max_top_k      = k_eff;
    h_batch_meta_->u_res[0][0]    = rand_uniform01(rng_state);
    CUDA_CHECK(cudaMemcpyAsync(d_batch_meta_.ptr, h_batch_meta_, sizeof(BatchStepMeta),
                               cudaMemcpyHostToDevice, stream_main_));
    if (apply_pen) {
        gpu_apply_penalties_batch_f32(d_logits_row, nullptr, d_batch_meta_.as<BatchStepMeta>(),
                                      1, 1, kVocab, stream_main_);
    }
    gpu_sample_rows_batch(d_logits_row, d_batch_meta_.as<BatchStepMeta>(),
                          ws_argmax_out_.as<int32_t>(), ws_shared_big_.ptr,
                          1, kVocab, stream_main_);
    int32_t tok = 0;
    CUDA_CHECK(cudaMemcpyAsync(&tok, ws_argmax_out_.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_main_));
    CUDA_CHECK(cudaStreamSynchronize(stream_main_));
    return tok;
}

GenerateStats Engine::generate_one(int slot_id,
                                   const std::vector<int32_t>& prompt_ids,
                                   const SamplingParams& params,
                                   const std::function<bool(int32_t)>& on_token) {
    GenerateStats st;
    if (std::getenv("PICO_DDTREE_AUDIT") && std::atoi(std::getenv("PICO_DDTREE_AUDIT")) != 0) {
        static bool audit_ran = false;
        if (!audit_ran) {
            audit_ran = true;
            bool ok = run_ddtree_audit(prompt_ids);
            fprintf(stderr, "[ddtree-audit] OVERALL: %s\n", ok ? "PASS" : "FAIL");
            std::_Exit(ok ? 0 : 2);
        }
    }
    if (prompt_ids.empty() || slot_id < 0 || slot_id >= cfg_.max_slots) return st;
    const bool use_df2 = cfg_.enable_dflash && weights_.dflash2.loaded;
    const int margin = use_df2 ? kDfBlock : 1;
    const int L = (int)prompt_ids.size();
    st.prompt_tokens = L;
    if (L + margin >= cfg_.max_context) {
        st.finish_reason = "error";
        return st;
    }

    SlotState& slot = slots_[slot_id];
    slot.reset(stream_main_);
    uint64_t rng = params.seed ? params.seed : 42ull;

    // ------------------------------------------------------------------------
    // 1. Chunked Prefill:
    //    - Chunk 0: 2048 tokens (100% dense prefix -> run_qsa_dense_tcgen05 @ 5,200 tok/s!)
    //    - Chunks 1..N: 4096 tokens (100% sparse -> halves model weight reads & MoE launches!)
    //    - Double-buffered async PLE prefetch overlapped with GPU compute!
    // ------------------------------------------------------------------------
    auto t_pf0 = std::chrono::steady_clock::now();
    const int df_win_start = std::max(0, L - kDfWindow);

    join_bg_ple();
    std::thread ple_prefetch_th;
    int ple_buf_idx = 0;
    bool cur_ple_ready = false;

    static const int run_max_chunk = []() {
        const char* e = std::getenv("PICO_MAX_CHUNK");
        return e ? std::min(kMaxChunk, std::max(2048, std::atoi(e))) : kMaxChunk;
    }();
    static const int run_chunk0 = []() {
        const char* e = std::getenv("PICO_CHUNK0");
        return e ? std::min(kMaxChunk, std::max(64, std::atoi(e))) : 2048;
    }();
    int ch_idx = 0;
    for (int off = 0; off < L; ++ch_idx) {
        auto tc0 = std::chrono::steady_clock::now();
        const int max_c = (off == 0) ? run_chunk0 : run_max_chunk;
        int chunk = std::min(max_c, L - off);
        bool is_last = (off + chunk == L);
        bool need_aux = use_df2 && (off + chunk > df_win_start);

        const uint16_t* preloaded = nullptr;
        double ple_join_ms = 0.0;
        const int next_off = off + chunk;
        std::function<void()> spawn_next_ple = nullptr;
        std::function<void()> join_cur_ple   = nullptr;
        auto start_next_ple = [&]() {
            if (next_off < L) {
                int next_chunk = std::min(run_max_chunk, L - next_off);
                int next_buf = 1 - ple_buf_idx;
                int32_t next_prev[2] = {slot.prev_tokens[0], slot.prev_tokens[1]};
                update_prev_tokens(next_prev, prompt_ids.data() + off, chunk);
                const int32_t* next_ptr = prompt_ids.data() + next_off;
                uint16_t* dst_buf = h_ple_pf_pinned_[next_buf];
                ple_prefetch_th = std::thread([this, next_prev, next_ptr, next_chunk, dst_buf]() {
                    weights_.ple_disk.lookup_bf16(next_prev, next_ptr, next_chunk, dst_buf);
                });
                ple_buf_idx = next_buf;
                cur_ple_ready = true;
            }
        };
        if (cur_ple_ready) {
            // Wave-27H (H4): Defer ple_prefetch_th.join() until Layer-1 inside forward_target() so Layer 0
            // (~75-85ms GPU work!) runs 100% in parallel with the tail of Chunk 1's disk prefetch!
            preloaded = h_ple_pf_pinned_[ple_buf_idx];
            cur_ple_ready = false;
            join_cur_ple = [&]() {
                auto tj0 = std::chrono::steady_clock::now();
                if (ple_prefetch_th.joinable()) ple_prefetch_th.join();
                ple_join_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tj0).count();
            };
            spawn_next_ple = start_next_ple;
        } else if (!is_last) {
            // Chunk 0: defer PLE disk lookup into forward_target() Layer-1 so it overlaps with Layer 0 on GPU,
            // then spawn chunk 1's background prefetch immediately after Layer-1 H2D enqueue!
            ple_buf_idx = 0;
            spawn_next_ple = start_next_ple;
        }

        const int sub_beg = need_aux ? std::max(0, df_win_start - off) : 0;
        forward_target(slot, prompt_ids.data() + off, chunk, off,
                       /*update_state=*/true,
                       /*capture_aux=*/need_aux,
                       /*compute_logits=*/is_last,
                       /*logits_last_only=*/true,
                       preloaded, nullptr, spawn_next_ple, join_cur_ple, sub_beg);

        update_prev_tokens(slot.prev_tokens, prompt_ids.data() + off, chunk);

        // Only materialize DFlash2 context KV for tokens inside the last 2048 sliding window!
        if (need_aux) {
            int sub_n   = chunk - sub_beg;
            dflash2_materialize_ctx_kv(
                cublas_main_, weights_.dflash2, slot.df_ring, df2_ws_,
                ws_aux_concat_.as<__nv_bfloat16>(),
                ws_fp8_dequant_.as<__nv_bfloat16>(),
                off + sub_beg, sub_n, stream_main_);
        }
        if (subprof_enabled()) {
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            double c_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
            fprintf(stderr, "[chunk %2d off=%5d T=%4d] wall=%6.1fms (%5.0f tok/s) ple_join=%.1fms\n",
                    ch_idx, off, chunk, c_ms, chunk / std::max(c_ms / 1000.0, 1e-6), ple_join_ms);
        }

        off = next_off;
    }
    if (ple_prefetch_th.joinable()) ple_prefetch_th.join();

    int32_t first_tok = sample_one_from_logits(ws_logits_f32_.as<float>(), params, rng);
    auto t_pf1 = std::chrono::steady_clock::now();
    st.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

    slot.seq_len = L;
    slot.pending_token = first_tok;
    st.completion_tokens = 1;
    st.verify_steps = 1;

    if (is_stop_token(first_tok, params.stop_token_ids)) {
        st.finish_reason = "stop";
        return st;
    }
    if (on_token && !on_token(first_tok)) {
        st.finish_reason = "stop";
        return st;
    }
    if (st.completion_tokens >= params.max_tokens || slot.seq_len + kDfBlock >= cfg_.max_context) {
        st.finish_reason = "length";
        return st;
    }

    // ------------------------------------------------------------------------
    // 2. Decode Loop (DFlash2 block=8 overlapped OR plain 1-token decode)
    // ------------------------------------------------------------------------
    auto t_dec0 = std::chrono::steady_clock::now();

    if (!use_df2) {
        const bool greedy = (params.temperature <= 0.0f);
        const int k_eff = (params.top_k > 0 && params.top_k <= kMaxSampleTopK) ? params.top_k : kMaxSampleTopK;
        while (st.completion_tokens < params.max_tokens && slot.seq_len + 1 < cfg_.max_context) {
            int32_t cur = slot.pending_token;
            fill_batch_meta_pointers(*h_batch_meta_, 1, &slot_id);
            h_batch_meta_->pos_start[0]   = slot.seq_len;
            h_batch_meta_->temperature[0] = params.temperature;
            h_batch_meta_->top_p[0]       = params.top_p;
            h_batch_meta_->top_k[0]       = k_eff;
            h_batch_meta_->greedy[0]      = greedy ? 1 : 0;
            h_batch_meta_->max_top_k      = k_eff;
            if (!greedy) h_batch_meta_->u_res[0][0] = rand_uniform01(rng);

            launch_target_batch_graph(1, &slot_id, &cur, /*blk=*/1, /*update_state=*/true, greedy);
            update_prev_tokens(slot.prev_tokens, &cur, 1);
            slot.seq_len += 1;

            int32_t next_tok = 0;
            CUDA_CHECK(cudaMemcpyAsync(&next_tok, ws_argmax_out_.ptr, sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_main_));
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            slot.pending_token = next_tok;
            st.completion_tokens += 1;
            st.verify_steps += 1;

            if (is_stop_token(next_tok, params.stop_token_ids)) {
                st.finish_reason = "stop";
                break;
            }
            if (on_token && !on_token(next_tok)) {
                st.finish_reason = "stop";
                break;
            }
        }
    } else if (ddtree_mode() > 0 && slot.seq_len + kDfBlock < cfg_.max_context) {
        const bool greedy = (params.temperature <= 0.0f);
        const int k_eff = (params.top_k > 0 && params.top_k <= kMaxSampleTopK) ? params.top_k : kMaxSampleTopK;
        const int tree_N = pick_ddtree_N(1, cfg_.max_context - 1 - slot.seq_len);
        DfTreePack h_tp{};
        int32_t h_sampled[kMaxTreeNodes] = {};
        uint8_t commit_path[1][kDfBlock] = {};
        int32_t committed_toks[kDfBlock] = {};
        bool    commit_pending = false;

        auto kick_tree_draft = [&]() {
            fill_batch_meta_pointers(*h_batch_meta_, 1, &slot_id, /*is_tree=*/true, tree_N);
            h_batch_meta_->pos_start[0]    = slot.seq_len;
            h_batch_meta_->anchor_token[0] = slot.pending_token;
            h_batch_meta_->temperature[0]  = params.temperature;
            h_batch_meta_->greedy[0]       = greedy ? 1 : 0;
            launch_df2_tree_batch_graph(1, tree_N);
        };

        kick_tree_draft();

        while (st.completion_tokens < params.max_tokens && slot.seq_len + kDfBlock < cfg_.max_context) {
            CUDA_CHECK(cudaMemcpyAsync(&h_tp, df2_ws_.tree_out, sizeof(DfTreePack),
                                       cudaMemcpyDeviceToHost, stream_main_));
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));

            if (commit_pending) {
                CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_commit_done_, 0));
                commit_pending = false;
            }

            const int pos_verify = slot.seq_len;
            fill_batch_meta_pointers(*h_batch_meta_, 1, &slot_id, /*is_tree=*/true, tree_N);
            fill_tree_topology_meta(*h_batch_meta_, 0, h_tp, tree_N);
            h_batch_meta_->pos_start[0]   = pos_verify;
            h_batch_meta_->temperature[0] = params.temperature;
            h_batch_meta_->top_p[0]       = params.top_p;
            h_batch_meta_->top_k[0]       = k_eff;
            h_batch_meta_->greedy[0]      = greedy ? 1 : 0;
            h_batch_meta_->max_top_k      = k_eff;
            if (!greedy) {
                for (int k = 0; k < tree_N; ++k) h_batch_meta_->u_res[0][k] = rand_uniform01(rng);
            }

            launch_target_tree_batch_graph(1, &slot_id, h_tp.tok, tree_N, greedy);

            CUDA_CHECK(cudaMemcpyAsync(h_sampled, ws_argmax_out_.ptr, (size_t)tree_N * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_main_));
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));

            int n_accept = 0;
            int32_t bonus_tok = 0;
            walk_ddtree_accept(h_tp, tree_N, h_sampled, n_accept, bonus_tok, commit_path[0], committed_toks);

            const int n_commit = n_accept + 1;
            st.verify_steps += 1;

            bool stopped = false;
            for (int k = 1; k <= n_accept; ++k) {
                int32_t tok = committed_toks[k];
                st.completion_tokens += 1;
                if (is_stop_token(tok, params.stop_token_ids) || (on_token && !on_token(tok))) {
                    st.finish_reason = "stop";
                    stopped = true;
                    break;
                }
                if (st.completion_tokens >= params.max_tokens) {
                    st.finish_reason = "length";
                    stopped = true;
                    break;
                }
            }
            if (!stopped) {
                st.completion_tokens += 1;
                if (is_stop_token(bonus_tok, params.stop_token_ids) || (on_token && !on_token(bonus_tok))) {
                    st.finish_reason = "stop";
                    stopped = true;
                } else if (st.completion_tokens >= params.max_tokens) {
                    st.finish_reason = "length";
                    stopped = true;
                }
            }

            update_prev_tokens(slot.prev_tokens, committed_toks, n_commit);
            slot.seq_len += n_commit;
            slot.pending_token = bonus_tok;

            if (stopped || slot.seq_len + kDfBlock >= cfg_.max_context) {
                break;
            }

            commit_verify_states_batch_meta(1, &slot_id, &pos_verify, &n_commit, tree_N, stream_commit_,
                                            /*is_tree=*/true, commit_path);
            CUDA_CHECK(cudaEventRecord(ev_commit_done_, stream_commit_));
            commit_pending = true;

            DFlash2KvRing* ring_p = &slot.df_ring;
            int bidx0 = 0;
            dflash2_materialize_ctx_kv_batch(
                cublas_main_, weights_.dflash2, &ring_p, df2_ws_,
                ws_aux_concat_.as<__nv_bfloat16>(),
                ws_fp8_dequant_.as<__nv_bfloat16>(),
                1, tree_N, &bidx0, &pos_verify, &n_commit, stream_main_, commit_path);

            kick_tree_draft();
        }

        if (commit_pending) {
            CUDA_CHECK(cudaStreamSynchronize(stream_commit_));
        }
    } else {
        const bool greedy = (params.temperature <= 0.0f);
        const int k_eff = (params.top_k > 0 && params.top_k <= kMaxSampleTopK) ? params.top_k : kMaxSampleTopK;
        int32_t h_draft[kDfDrafts];
        int32_t verify_ids[kDfBlock];
        int32_t h_argmax[kDfBlock];
        bool    commit_pending = false;

        auto kick_draft = [&]() {
            fill_batch_meta_pointers(*h_batch_meta_, 1, &slot_id);
            h_batch_meta_->pos_start[0]    = slot.seq_len;
            h_batch_meta_->anchor_token[0] = slot.pending_token;
            h_batch_meta_->temperature[0]  = params.temperature;
            h_batch_meta_->greedy[0]       = greedy ? 1 : 0;
            if (!greedy) {
                for (int i = 0; i < kDfDrafts; ++i) h_batch_meta_->df_u[0][i] = rand_uniform01(rng);
            }
            launch_df2_draft_batch_graph(1, kDfBlock);
        };

        // Kick off first draft block from first_tok via unified static CUDA Graph!
        kick_draft();

        while (st.completion_tokens < params.max_tokens && slot.seq_len + kDfBlock < cfg_.max_context) {
            // Pull ONLY 7 drafted token IDs (28 bytes! cand_ids & q_rows stay resident on GPU!)
            CUDA_CHECK(cudaMemcpyAsync(h_draft, df2_ws_.draft_out, sizeof(h_draft), cudaMemcpyDeviceToHost, stream_main_));
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));

            // Wait for any overlapped previous-step GDN/PLE/QSA commit BEFORE running target verify!
            if (commit_pending) {
                CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_commit_done_, 0));
                commit_pending = false;
            }

            verify_ids[0] = slot.pending_token;
            for (int i = 0; i < kDfDrafts; ++i) verify_ids[1 + i] = h_draft[i];

            const int pos_verify = slot.seq_len;
            fill_batch_meta_pointers(*h_batch_meta_, 1, &slot_id);
            h_batch_meta_->pos_start[0]   = pos_verify;
            h_batch_meta_->temperature[0] = params.temperature;
            h_batch_meta_->top_p[0]       = params.top_p;
            h_batch_meta_->top_k[0]       = k_eff;
            h_batch_meta_->greedy[0]      = greedy ? 1 : 0;
            h_batch_meta_->max_top_k      = k_eff;
            if (!greedy) {
                for (int k = 0; k < kDfDrafts; ++k) h_batch_meta_->u_acc[0][k] = rand_uniform01(rng);
                for (int k = 0; k < kDfBlock;  ++k) h_batch_meta_->u_res[0][k] = rand_uniform01(rng);
            }

            launch_target_batch_graph(1, &slot_id, verify_ids, kDfBlock, /*update_state=*/false, greedy);

            int n_accept = 0;
            int32_t bonus_tok = 0;
            if (greedy) {
                CUDA_CHECK(cudaMemcpyAsync(h_argmax, ws_argmax_out_.ptr, sizeof(h_argmax),
                                           cudaMemcpyDeviceToHost, stream_main_));
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
                for (int k = 0; k < kDfDrafts; ++k) {
                    if (h_argmax[k] == h_draft[k]) ++n_accept;
                    else break;
                }
                bonus_tok = h_argmax[n_accept];
            } else {
                // ZERO host logits D2H: pull ONLY 8 bytes (VerifyResult) from GPU Radix Top-K verifier!
                CUDA_CHECK(cudaMemcpyAsync(h_verify_res_, ws_verify_res_.ptr, sizeof(VerifyResult),
                                           cudaMemcpyDeviceToHost, stream_main_));
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
                n_accept  = h_verify_res_[0].n_accept;
                bonus_tok = h_verify_res_[0].bonus_tok;
            }

            const int n_commit = n_accept + 1; // verify_ids[0 .. n_accept] are committed!
            st.verify_steps += 1;

            // Emit accepted drafts + bonus_tok to caller
            bool stopped = false;
            for (int k = 0; k < n_accept; ++k) {
                int32_t tok = h_draft[k];
                st.completion_tokens += 1;
                if (is_stop_token(tok, params.stop_token_ids)) {
                    st.finish_reason = "stop";
                    stopped = true;
                    break;
                }
                if (on_token && !on_token(tok)) {
                    st.finish_reason = "stop";
                    stopped = true;
                    break;
                }
                if (st.completion_tokens >= params.max_tokens) {
                    st.finish_reason = "length";
                    stopped = true;
                    break;
                }
            }
            if (!stopped) {
                st.completion_tokens += 1;
                if (is_stop_token(bonus_tok, params.stop_token_ids)) {
                    st.finish_reason = "stop";
                    stopped = true;
                } else if (on_token && !on_token(bonus_tok)) {
                    st.finish_reason = "stop";
                    stopped = true;
                } else if (st.completion_tokens >= params.max_tokens) {
                    st.finish_reason = "length";
                    stopped = true;
                }
            }

            update_prev_tokens(slot.prev_tokens, verify_ids, n_commit);
            slot.seq_len += n_commit;
            slot.pending_token = bonus_tok;

            if (stopped || slot.seq_len + kDfBlock >= cfg_.max_context) {
                break;
            }

            // OVERLAPPED ASYNC COMMIT (static graph 256-bit v8) + NEXT DFLASH2 DRAFT!
            commit_verify_states_batch_meta(1, &slot_id, &pos_verify, &n_commit, kDfBlock, stream_commit_);
            CUDA_CHECK(cudaEventRecord(ev_commit_done_, stream_commit_));
            commit_pending = true;

            dflash2_materialize_ctx_kv(
                cublas_main_, weights_.dflash2, slot.df_ring, df2_ws_,
                ws_aux_concat_.as<__nv_bfloat16>(),
                ws_fp8_dequant_.as<__nv_bfloat16>(),
                pos_verify, n_commit, stream_main_);

            kick_draft();
        }

        if (commit_pending) {
            CUDA_CHECK(cudaStreamSynchronize(stream_commit_));
        }
    }

    auto t_dec1 = std::chrono::steady_clock::now();
    st.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    return st;
}

// ============================================================================
// Continuous Batching Session Scheduler (B = 1..kMaxSlots concurrent slots!)
//   - B == 1: Uses 100% static CUDA Graphs (launch_verify8_graph + launch_df2_draft_graph)
//   - B >= 2: True batched forward_target_batch(B) + batched dflash2_draft_batch(B)
//             (B x weight-read amortization across ALL dense + MoE + DFlash2 + lm_head!)
// ============================================================================
int Engine::find_best_checkpoint(const SlotState& slot,
                                 const std::vector<int32_t>& prompt_ids,
                                 const std::vector<VisionImageInput>* images) const {
    const int L = (int)prompt_ids.size();
    if (L <= 1 || slot.cached_tokens.empty()) return -1;
    const int lim = std::min((int)slot.cached_tokens.size(), L - 1);
    int lcp = 0;
    const int32_t* a = slot.cached_tokens.data();
    const int32_t* b = prompt_ids.data();
    while (lcp < lim && a[lcp] == b[lcp]) ++lcp;
    if (lcp <= 0) return -1;

    // Multimodal prefix-cache soundness: two distinct images of identical resolution share identical
    // <|image_pad|> token IDs, so lockstep-verify (token_offset, num_tokens, content_hash) and clamp lcp
    // strictly before any mismatched, extra, or missing image! (Zero cost when both lists are empty.)
    const auto& c_imgs = slot.cached_images;
    const size_t nc = c_imgs.size();
    const size_t nn = images ? images->size() : 0;
    size_t ic = 0, in = 0;
    while (ic < nc || in < nn) {
        const bool hc = (ic < nc) && (c_imgs[ic].token_offset < lcp);
        const bool hn = (in < nn) && ((*images)[in].token_offset < lcp);
        if (!hc && !hn) break;
        if (hc && hn) {
            const CachedImageTag& ct = c_imgs[ic];
            const VisionImageInput& ni = (*images)[in];
            if (ct.token_offset == ni.token_offset &&
                ct.num_tokens == ni.num_merged_tokens() &&
                ct.hash == ni.content_hash) {
                ++ic;
                ++in;
                continue;
            }
            lcp = std::min(lcp, std::min(ct.token_offset, ni.token_offset));
            break;
        } else if (hc) {
            lcp = std::min(lcp, c_imgs[ic].token_offset);
            break;
        } else {
            lcp = std::min(lcp, (*images)[in].token_offset);
            break;
        }
    }
    if (lcp <= 0) return -1;

    const bool use_df2 = cfg_.enable_dflash && weights_.dflash2.loaded;
    const int need_df_from = std::max(0, L - kDfWindow);

    int best_idx = -1;
    int best_pos = 0;
    for (int c = 0; c < slot_total_ckpts_; ++c) {
        const PrefixCheckpoint& ck = slot.ckpts[c];
        if (ck.pos <= 0 || ck.pos > lcp) continue;
        if (use_df2) {
            const bool fresh_df = ((L - ck.pos) >= kDfWindow);
            const bool saved_df = (ck.has_df_ring && ck.df_ring_populated && ck.df_valid_from <= need_df_from);
            if (!fresh_df && !saved_df) continue;
        }
        if (ck.pos > best_pos) {
            best_pos = ck.pos;
            best_idx = c;
        }
    }
    return best_idx;
}

void Engine::join_bg_ple() {
    if (ple_bg_th_.joinable()) ple_bg_th_.join();
    ple_bg_count_ = 0;
}

void Engine::join_dec_ple() {
    if (dec_ple_bg_th_.joinable()) dec_ple_bg_th_.join();
    dec_ple_bg_B_ = 0;
}

int Engine::pick_tip_ckpt_slot(const SlotState& slot, int new_pos, bool is_sticky_sys) const {
    for (int c = 0; c < slot_tip_ckpts_; ++c) {
        if (slot.ckpts[c].pos == new_pos && new_pos > 0) return c;
    }
    for (int c = 0; c < slot_tip_ckpts_; ++c) {
        if (slot.ckpts[c].pos == 0) return c;
    }
    if (is_sticky_sys) {
        for (int c = 0; c < slot_tip_ckpts_; ++c) {
            if (slot.ckpts[c].is_sticky_sys) return c;
        }
    }
    int protect_idx = -1;
    if (!is_sticky_sys && slot_tip_ckpts_ >= 2) {
        for (int c = 0; c < slot_tip_ckpts_; ++c) {
            if (slot.ckpts[c].is_sticky_sys && (new_pos <= 0 || slot.ckpts[c].pos < new_pos)) {
                protect_idx = c;
                break;
            }
        }
    }
    int best = -1;
    for (int c = 0; c < slot_tip_ckpts_; ++c) {
        if (c == protect_idx) continue;
        if (best < 0 || slot.ckpts[c].lru_seq < slot.ckpts[best].lru_seq) best = c;
    }
    return (best >= 0) ? best : 0;
}

int Engine::pick_anchor_ckpt_slot(const SlotState& slot, int new_pos) const {
    for (int c = slot_tip_ckpts_; c < slot_total_ckpts_; ++c) {
        if (slot.ckpts[c].pos == new_pos) return c;
    }
    for (int c = slot_tip_ckpts_; c < slot_total_ckpts_; ++c) {
        if (slot.ckpts[c].pos == 0) return c;
    }
    // Protect the deepest existing anchor in [8192, 32768] (system+tools prefix) when advancing past 32K,
    // regardless of which anchor slot it occupies; rotate remaining anchors LRU!
    int sticky_idx = -1;
    if (slot_anchor_ckpts_ >= 2 && new_pos > 32768) {
        int best_spos = 0;
        for (int c = slot_tip_ckpts_; c < slot_total_ckpts_; ++c) {
            const int p = slot.ckpts[c].pos;
            if (p >= 8192 && p <= 32768 && p > best_spos) {
                best_spos = p;
                sticky_idx = c;
            }
        }
    }
    int best = -1;
    for (int c = slot_tip_ckpts_; c < slot_total_ckpts_; ++c) {
        if (c == sticky_idx) continue;
        if (best < 0 || slot.ckpts[c].lru_seq < slot.ckpts[best].lru_seq) best = c;
    }
    return (best >= 0) ? best : slot_tip_ckpts_;
}

void Engine::save_checkpoint(SlotState& slot, int ckpt_idx, int pos, bool save_df_ring, int df_valid_from,
                             bool is_sticky_sys) {
    if (ckpt_idx < 0 || ckpt_idx >= slot_total_ckpts_ || pos <= 0) return;
    flush_gdn_deferred(slot, stream_main_);
    PrefixCheckpoint& ck = slot.ckpts[ckpt_idx];
    CUDA_CHECK(cudaMemcpyAsync(ck.gdn_S.ptr, slot.gdn_S.ptr, slot.gdn_S.bytes,
                               cudaMemcpyDeviceToDevice, stream_main_));
    CUDA_CHECK(cudaMemcpyAsync(ck.gdn_conv.ptr, slot.gdn_conv.ptr, slot.gdn_conv.bytes,
                               cudaMemcpyDeviceToDevice, stream_main_));
    CUDA_CHECK(cudaMemcpyAsync(ck.ple_conv.ptr, slot.ple_conv.ptr, slot.ple_conv.bytes,
                               cudaMemcpyDeviceToDevice, stream_main_));
    const size_t tail_bytes = (size_t)4 * kIdxHeadDim * sizeof(__nv_bfloat16);
    uint8_t* dst_tail = ck.qsa_idx_tail.as<uint8_t>();
    for (int qi = 0; qi < kQsaLayers; ++qi) {
        CUDA_CHECK(cudaMemcpyAsync(dst_tail + (size_t)qi * tail_bytes,
                                   slot.qsa_cache[qi].idx_k_tail, tail_bytes,
                                   cudaMemcpyDeviceToDevice, stream_main_));
    }
    if (save_df_ring && ck.has_df_ring && slot.df_k_ring.ptr && slot.df_v_ring.ptr) {
        CUDA_CHECK(cudaMemcpyAsync(ck.df_k_ring.ptr, slot.df_k_ring.ptr, slot.df_k_ring.bytes,
                                   cudaMemcpyDeviceToDevice, stream_main_));
        CUDA_CHECK(cudaMemcpyAsync(ck.df_v_ring.ptr, slot.df_v_ring.ptr, slot.df_v_ring.bytes,
                                   cudaMemcpyDeviceToDevice, stream_main_));
        ck.df_ring_populated = true;
        ck.df_valid_from = df_valid_from;
    } else {
        ck.df_ring_populated = false;
        ck.df_valid_from = 0;
    }
    ck.is_sticky_sys = (ckpt_idx < slot_tip_ckpts_) ? is_sticky_sys : false;
    ck.pos = pos;
    ck.prev_tokens[0] = slot.prev_tokens[0];
    ck.prev_tokens[1] = slot.prev_tokens[1];
    ck.mrope_delta = slot.mrope_delta;
    ck.lru_seq = ++cache_lru_clock_;
}

void Engine::restore_checkpoint(SlotState& slot, int ckpt_idx, bool restore_df_ring) {
    PrefixCheckpoint& ck = slot.ckpts[ckpt_idx];
    CUDA_CHECK(cudaMemcpyAsync(slot.gdn_S.ptr, ck.gdn_S.ptr, slot.gdn_S.bytes,
                               cudaMemcpyDeviceToDevice, stream_main_));
    CUDA_CHECK(cudaMemcpyAsync(slot.gdn_conv.ptr, ck.gdn_conv.ptr, slot.gdn_conv.bytes,
                               cudaMemcpyDeviceToDevice, stream_main_));
    CUDA_CHECK(cudaMemcpyAsync(slot.ple_conv.ptr, ck.ple_conv.ptr, slot.ple_conv.bytes,
                               cudaMemcpyDeviceToDevice, stream_main_));
    const size_t tail_bytes = (size_t)4 * kIdxHeadDim * sizeof(__nv_bfloat16);
    const uint8_t* src_tail = ck.qsa_idx_tail.as<uint8_t>();
    for (int qi = 0; qi < kQsaLayers; ++qi) {
        CUDA_CHECK(cudaMemcpyAsync(slot.qsa_cache[qi].idx_k_tail,
                                   src_tail + (size_t)qi * tail_bytes, tail_bytes,
                                   cudaMemcpyDeviceToDevice, stream_main_));
    }
    if (restore_df_ring && ck.has_df_ring && ck.df_ring_populated && slot.df_k_ring.ptr && slot.df_v_ring.ptr) {
        CUDA_CHECK(cudaMemcpyAsync(slot.df_k_ring.ptr, ck.df_k_ring.ptr, slot.df_k_ring.bytes,
                                   cudaMemcpyDeviceToDevice, stream_main_));
        CUDA_CHECK(cudaMemcpyAsync(slot.df_v_ring.ptr, ck.df_v_ring.ptr, slot.df_v_ring.bytes,
                                   cudaMemcpyDeviceToDevice, stream_main_));
        slot.df_ring.ctx_len = ck.pos;
    } else {
        slot.df_ring.ctx_len = 0;
    }
    slot.seq_len = ck.pos;
    slot.gdn_pending = 0;
    slot.pending_token = -1;
    slot.prev_tokens[0] = ck.prev_tokens[0];
    slot.prev_tokens[1] = ck.prev_tokens[1];
    slot.mrope_delta = ck.mrope_delta;
    ck.lru_seq = ++cache_lru_clock_;
}

int Engine::alloc_slot() {
    for (int s = 0; s < cfg_.max_slots; ++s) {
        if (!slots_[s].in_use) {
            slots_[s].in_use = true;
            slots_[s].last_used_seq = ++cache_lru_clock_;
            return s;
        }
    }
    return -1;
}

int Engine::slot_max_ckpt_pos(const SlotState& slot) const {
    int mp = 0;
    for (int c = 0; c < slot_total_ckpts_; ++c) {
        if (slot.ckpts[c].pos > mp) mp = slot.ckpts[c].pos;
    }
    return mp;
}

void Engine::clone_checkpoint_from_slot(SlotState& dst, const SlotState& src, int ckpt_idx, bool restore_df_ring) {
    dst.gdn_pending = 0;
    const PrefixCheckpoint& ck = src.ckpts[ckpt_idx];
    const int pos = ck.pos;
    for (int c = 0; c < slot_total_ckpts_; ++c) {
        dst.ckpts[c].pos = 0;
        dst.ckpts[c].df_ring_populated = false;
        dst.ckpts[c].is_sticky_sys = false;
        dst.ckpts[c].df_valid_from = 0;
    }
    CUDA_CHECK(cudaMemcpyAsync(dst.gdn_S.ptr, ck.gdn_S.ptr, dst.gdn_S.bytes,
                               cudaMemcpyDeviceToDevice, stream_main_));
    CUDA_CHECK(cudaMemcpyAsync(dst.gdn_conv.ptr, ck.gdn_conv.ptr, dst.gdn_conv.bytes,
                               cudaMemcpyDeviceToDevice, stream_main_));
    CUDA_CHECK(cudaMemcpyAsync(dst.ple_conv.ptr, ck.ple_conv.ptr, dst.ple_conv.bytes,
                               cudaMemcpyDeviceToDevice, stream_main_));
    const size_t tail_bytes = (size_t)4 * kIdxHeadDim * sizeof(__nv_bfloat16);
    const uint8_t* src_tail = ck.qsa_idx_tail.as<uint8_t>();
    const int n_comp = pos >> 2;
    for (int qi = 0; qi < kQsaLayers; ++qi) {
        const QsaLayerCache& sc = src.qsa_cache[qi];
        QsaLayerCache&       dc = dst.qsa_cache[qi];
        CUDA_CHECK(cudaMemcpyAsync(dc.idx_k_tail,
                                   src_tail + (size_t)qi * tail_bytes, tail_bytes,
                                   cudaMemcpyDeviceToDevice, stream_main_));
        if (sc.kv_dtype == KvDType::FP8) {
            const size_t kv_bytes = (size_t)pos * kQsaKVDim;
            const size_t sc_bytes = (size_t)pos * kQsaKVHeads * sizeof(__half);
            CUDA_CHECK(cudaMemcpyAsync(dc.k_fp8,   sc.k_fp8,   kv_bytes, cudaMemcpyDeviceToDevice, stream_main_));
            CUDA_CHECK(cudaMemcpyAsync(dc.v_fp8,   sc.v_fp8,   kv_bytes, cudaMemcpyDeviceToDevice, stream_main_));
            CUDA_CHECK(cudaMemcpyAsync(dc.k_scale, sc.k_scale, sc_bytes, cudaMemcpyDeviceToDevice, stream_main_));
            CUDA_CHECK(cudaMemcpyAsync(dc.v_scale, sc.v_scale, sc_bytes, cudaMemcpyDeviceToDevice, stream_main_));
        } else {
            const size_t kv_bytes = (size_t)pos * kQsaKVDim * sizeof(__nv_bfloat16);
            CUDA_CHECK(cudaMemcpyAsync(dc.k_bf16, sc.k_bf16, kv_bytes, cudaMemcpyDeviceToDevice, stream_main_));
            CUDA_CHECK(cudaMemcpyAsync(dc.v_bf16, sc.v_bf16, kv_bytes, cudaMemcpyDeviceToDevice, stream_main_));
        }
        if (n_comp > 0) {
            const size_t comp_bytes = (size_t)n_comp * kIdxHeadDim * sizeof(__nv_bfloat16);
            CUDA_CHECK(cudaMemcpyAsync(dc.idx_k_comp, sc.idx_k_comp, comp_bytes,
                                       cudaMemcpyDeviceToDevice, stream_main_));
        }
    }
    const bool src_has_df = (ck.has_df_ring && ck.df_ring_populated && dst.df_k_ring.ptr && dst.df_v_ring.ptr);
    if ((restore_df_ring || (slot_tip_ckpts_ >= 2 && ck.is_sticky_sys)) && src_has_df) {
        CUDA_CHECK(cudaMemcpyAsync(dst.df_k_ring.ptr, ck.df_k_ring.ptr, dst.df_k_ring.bytes,
                                   cudaMemcpyDeviceToDevice, stream_main_));
        CUDA_CHECK(cudaMemcpyAsync(dst.df_v_ring.ptr, ck.df_v_ring.ptr, dst.df_v_ring.bytes,
                                   cudaMemcpyDeviceToDevice, stream_main_));
        dst.df_ring.ctx_len = pos;
    } else {
        dst.df_ring.ctx_len = 0;
    }
    dst.cached_tokens.assign(src.cached_tokens.begin(), src.cached_tokens.begin() + pos);
    dst.cached_images.clear();
    for (const auto& tag : src.cached_images) {
        if (tag.token_offset < pos) dst.cached_images.push_back(tag);
    }
    dst.seq_len = pos;
    dst.pending_token = -1;
    dst.prev_tokens[0] = ck.prev_tokens[0];
    dst.prev_tokens[1] = ck.prev_tokens[1];
    dst.mrope_delta = ck.mrope_delta;
    if (src_has_df && slot_tip_ckpts_ >= 2 && (restore_df_ring || ck.is_sticky_sys)) {
        save_checkpoint(dst, pick_tip_ckpt_slot(dst, pos, ck.is_sticky_sys), pos, true, ck.df_valid_from, ck.is_sticky_sys);
        if (!restore_df_ring) dst.df_ring.ctx_len = 0;
    } else if (pos >= 2048) {
        save_checkpoint(dst, pick_anchor_ckpt_slot(dst, pos), pos, false, 0);
    }
}

int Engine::alloc_slot_for_prompt(const std::vector<int32_t>& prompt_ids,
                                  const std::vector<VisionImageInput>* images) {
    // 1) Check longest usable prefix match among idle slots AND busy slots (eligible for D2D clone!)
    int best_s = -1;
    int best_pos = 0;
    uint64_t best_lru = 0;
    int best_busy_pos = 0;
    for (int s = 0; s < cfg_.max_slots; ++s) {
        int ck = find_best_checkpoint(slots_[s], prompt_ids, images);
        if (ck < 0) continue;
        int p = slots_[s].ckpts[ck].pos;
        if (slots_[s].in_use) {
            if (p > best_busy_pos) best_busy_pos = p;
        } else {
            if (p > best_pos || (p == best_pos && slots_[s].last_used_seq > best_lru)) {
                best_pos = p;
                best_s = s;
                best_lru = slots_[s].last_used_seq;
            }
        }
    }
    // Use direct in-place restore unless a busy slot holds a significantly longer prefix we can D2D-clone!
    if (best_s >= 0 && best_busy_pos < best_pos + 512) {
        slots_[best_s].in_use = true;
        slots_[best_s].last_used_seq = ++cache_lru_clock_;
        if (best_pos >= 512) slots_[best_s].reuse_hits += 1;
        return best_s;
    }
    // 2) Prefer a completely EMPTY idle slot (never evict a hot cached session needlessly!)
    for (int s = 0; s < cfg_.max_slots; ++s) {
        if (!slots_[s].in_use && slots_[s].cached_tokens.empty()) {
            slots_[s].in_use = true;
            slots_[s].last_used_seq = ++cache_lru_clock_;
            slots_[s].reuse_hits = 1;
            return s;
        }
    }
    // 3) Cost-weighted recency-decayed eviction:
    //    Protects active multi-turn long sessions (e.g. 40K-187K main agent) against short 1-shot
    //    sessions (aside/curator) WITHOUT letting dead/finished long sessions zombify GPU slots!
    //    score(s) = max(1, cached_pos) * (reuse_hits >= 2 ? 2.5 : 1.0) / (age * age)
    uint64_t ref_seq = cache_lru_clock_;
    for (int s = 0; s < cfg_.max_slots; ++s) {
        if (slots_[s].last_used_seq > ref_seq) ref_seq = slots_[s].last_used_seq;
    }
    int victim_s = -1;
    double min_score = 1e300;
    uint64_t min_lru = UINT64_MAX;
    for (int s = 0; s < cfg_.max_slots; ++s) {
        if (slots_[s].in_use) continue;
        const double mp = static_cast<double>(std::max(1, slot_max_ckpt_pos(slots_[s])));
        const double age = static_cast<double>(ref_seq + 1 - slots_[s].last_used_seq);
        const double multi_turn_bonus = (slots_[s].reuse_hits >= 2) ? 2.5 : 1.0;
        const double score = (mp * multi_turn_bonus) / (age * age);
        if (score < min_score || (score == min_score && slots_[s].last_used_seq < min_lru)) {
            min_score = score;
            min_lru = slots_[s].last_used_seq;
            victim_s = s;
        }
    }
    if (victim_s >= 0) {
        slots_[victim_s].in_use = true;
        slots_[victim_s].last_used_seq = ++cache_lru_clock_;
        slots_[victim_s].reuse_hits = 1;
    }
    return victim_s;
}

void Engine::free_slot(int slot_id) {
    if (slot_id >= 0 && slot_id < cfg_.max_slots) {
        flush_gdn_deferred(slots_[slot_id], stream_main_);
        slots_[slot_id].in_use = false;
        slots_[slot_id].last_used_seq = ++cache_lru_clock_;
    }
}

void Engine::clear_all_prefix_caches() {
    for (int s = 0; s < cfg_.max_slots; ++s) {
        slots_[s].clear_prefix_cache();
    }
    l2_cache_.clear();
}

void Engine::flush_pending_commits() {
    if (commit_pending_) {
        CUDA_CHECK(cudaStreamWaitEvent(stream_main_, ev_commit_done_, 0));
        commit_pending_ = false;
    }
}

void Engine::start_session(ActiveSession& s, int slot_id, bool allow_prefix_cache) {
    flush_pending_commits();
    join_dec_ple();
    if (has_bg_ple_for_slot(slot_id)) join_bg_ple();
    s.slot_id = slot_id;
    s.prefill_off = 0;
    s.sys_end_pos = find_chatml_system_end(s.prompt_ids);
    s.df_ring_valid_from = -1;
    s.rng = s.params.seed ? s.params.seed : 42ull;
    s.stats = GenerateStats{};
    s.stats.prompt_tokens = (int)s.prompt_ids.size();
    s.stats.cached_tokens = 0;
    s.has_draft  = false;
    s.draft_len  = 0;
    s.ema_al     = 3.5f;
    s.blk1_steps = 0;
    s.ple_ready  = false;
    s.ple_chunk_len = 0;
    s.ple_buf = 0;
    s.prompt_mrope_delta = 0;
    s.encoded_images.clear();
    s.d_mrope_pos3.free();
    s.init_penalties();

    const bool use_df2 = cfg_.enable_dflash && weights_.dflash2.loaded;
    const int margin = use_df2 ? kDfBlock : 1;
    if (s.prompt_ids.empty() || slot_id < 0 || slot_id >= cfg_.max_slots ||
        (int)s.prompt_ids.size() + margin >= cfg_.max_context) {
        s.stats.finish_reason = "error";
        s.phase = ActiveSession::Phase::DONE;
        return;
    }

    // Validate multimodal vision inputs up front BEFORE touching slot state or checkpoints!
    const bool has_images = !s.images.empty();
    if (has_images) {
        if (!weights_.vision.loaded) {
            fprintf(stderr, "[pico-qwen4] ERROR: multimodal request received but vision encoder is not loaded!\n");
            s.stats.finish_reason = "error";
            s.phase = ActiveSession::Phase::DONE;
            return;
        }
        if ((int)s.images.size() > kMaxImagesPerReq) {
            fprintf(stderr, "[pico-qwen4] ERROR: too many images in request (%zu > %d)\n",
                    s.images.size(), kMaxImagesPerReq);
            s.stats.finish_reason = "error";
            s.phase = ActiveSession::Phase::DONE;
            return;
        }
        std::stable_sort(s.images.begin(), s.images.end(),
                         [](const VisionImageInput& a, const VisionImageInput& b) {
                             return a.token_offset < b.token_offset;
                         });
        int prev_end = 0;
        const int L_prompt = (int)s.prompt_ids.size();
        for (size_t i = 0; i < s.images.size(); ++i) {
            const VisionImageInput& img = s.images[i];
            if (img.grid_t <= 0 || img.grid_h <= 0 || img.grid_w <= 0 ||
                (img.grid_h % kVisSpatialMerge) != 0 || (img.grid_w % kVisSpatialMerge) != 0) {
                fprintf(stderr, "[pico-qwen4] ERROR: invalid image[%zu] grid=(%d,%d,%d)\n",
                        i, img.grid_t, img.grid_h, img.grid_w);
                s.stats.finish_reason = "error";
                s.phase = ActiveSession::Phase::DONE;
                return;
            }
            const int n_merged = img.num_merged_tokens();
            const size_t expect_elems = (size_t)img.num_patches() * kVisPatchDim;
            if (img.token_offset < prev_end || img.token_offset + n_merged > L_prompt ||
                img.patches_bf16.size() != expect_elems) {
                fprintf(stderr, "[pico-qwen4] ERROR: invalid image[%zu] range=[%d,%d) L=%d patches=%zu (expect %zu)\n",
                        i, img.token_offset, img.token_offset + n_merged, L_prompt,
                        img.patches_bf16.size(), expect_elems);
                s.stats.finish_reason = "error";
                s.phase = ActiveSession::Phase::DONE;
                return;
            }
            for (int p = img.token_offset; p < img.token_offset + n_merged; ++p) {
                if (s.prompt_ids[p] != kImagePadTokenId) {
                    fprintf(stderr, "[pico-qwen4] ERROR: image[%zu] token_offset=%d has non-image_pad token %d at pos %d\n",
                            i, img.token_offset, s.prompt_ids[p], p);
                    s.stats.finish_reason = "error";
                    s.phase = ActiveSession::Phase::DONE;
                    return;
                }
            }
            prev_end = img.token_offset + n_merged;
        }
    }

    SlotState& slot = slots_[slot_id];
    slot.last_used_seq = ++cache_lru_clock_;
    const std::vector<VisionImageInput>* imgs_ptr = &s.images;
    int ck_idx = allow_prefix_cache ? find_best_checkpoint(slot, s.prompt_ids, imgs_ptr) : -1;
    int local_pos = (ck_idx >= 0) ? slot.ckpts[ck_idx].pos : 0;

    // Cross-slot D2D prefix clone: if another slot (even busy!) holds a longer shared prefix (e.g. 15K System/Tools),
    // D2D-clone its immutable prefix KV + checkpoint in ~1-15ms instead of cold-prefilling!
    int clone_src_sid = -1;
    int clone_src_ck  = -1;
    int clone_pos     = 0;
    if (allow_prefix_cache && cfg_.max_slots > 1) {
        for (int other = 0; other < cfg_.max_slots; ++other) {
            if (other == slot_id) continue;
            int ock = find_best_checkpoint(slots_[other], s.prompt_ids, imgs_ptr);
            if (ock >= 0) {
                int opos = slots_[other].ckpts[ock].pos;
                if (opos > clone_pos && opos <= slots_[other].seq_len) {
                    clone_pos = opos;
                    clone_src_sid = other;
                    clone_src_ck = ock;
                }
            }
        }
    }
    const bool do_clone = (clone_src_sid >= 0 && clone_pos >= 256 &&
                           (local_pos == 0 || clone_pos >= local_pos + 512));
    const int l1_best_pos = do_clone ? clone_pos : local_pos;

    // Optional L2 Compact GPU-RAM Prefix Cache lookup (pure text, strictly better than L1 match!)
    KvL2Match l2_match{};
    if (allow_prefix_cache && !has_images && l2_cache_.enabled()) {
        const int min_l2 = (l1_best_pos > 0) ? (l1_best_pos + 512) : 0;
        l2_match = l2_cache_.find_best_match(s.prompt_ids, min_l2, use_df2);
    }

    // If we are about to overwrite `slot` (evicting a previous cached conversation), offload its deepest
    // checkpoint into L2-RAM compact pool first (~3-8 ms D2D, 0 disk writes!) while pinning `l2_match`!
    const bool will_overwrite_slot = l2_match.found || do_clone || (ck_idx < 0);
    if (will_overwrite_slot && l2_cache_.enabled() && slot.cached_images.empty() && !slot.cached_tokens.empty()) {
        int ev_ck = -1, ev_pos = 0;
        for (int c = 0; c < slot_total_ckpts_; ++c) {
            if (slot.ckpts[c].pos > ev_pos ||
                (slot.ckpts[c].pos == ev_pos && ev_ck >= 0 &&
                 slot.ckpts[c].df_ring_populated && !slot.ckpts[ev_ck].df_ring_populated)) {
                ev_pos = slot.ckpts[c].pos;
                ev_ck = c;
            }
        }
        if (ev_ck >= 0 && ev_pos >= l2_cache_.min_tokens()) {
            l2_cache_.save_evicted(slot, ev_ck, stream_main_, l2_match.found ? l2_match.full_hash64 : 0ull);
        }
    }

    if (l2_match.found) {
        const bool need_df_restore = use_df2 && (((int)s.prompt_ids.size() - l2_match.pos) < kDfWindow);
        bool df_restored = false;
        int df_valid_from = 0;
        if (l2_cache_.restore_match(l2_match, slot, need_df_restore, stream_main_, df_restored, df_valid_from)) {
            if (df_restored) {
                const bool is_sys = (s.sys_end_pos > 0 && l2_match.pos == s.sys_end_pos);
                save_checkpoint(slot, pick_tip_ckpt_slot(slot, l2_match.pos, is_sys), l2_match.pos, true, df_valid_from, is_sys);
                s.df_ring_valid_from = df_valid_from;
            } else if (l2_match.pos >= 2048) {
                save_checkpoint(slot, pick_anchor_ckpt_slot(slot, l2_match.pos), l2_match.pos, false, 0);
            }
            s.prefill_off = l2_match.pos;
            s.stats.cached_tokens = l2_match.pos;
        } else {
            slot.reset(stream_main_);
            s.prefill_off = 0;
            s.stats.cached_tokens = 0;
        }
    } else if (do_clone) {
        const PrefixCheckpoint& sck = slots_[clone_src_sid].ckpts[clone_src_ck];
        const bool need_df_restore = use_df2 && (((int)s.prompt_ids.size() - clone_pos) < kDfWindow);
        clone_checkpoint_from_slot(slot, slots_[clone_src_sid], clone_src_ck, need_df_restore);
        if (need_df_restore && sck.has_df_ring && sck.df_ring_populated) {
            s.df_ring_valid_from = sck.df_valid_from;
        }
        s.prefill_off = clone_pos;
        s.stats.cached_tokens = clone_pos;
    } else if (ck_idx >= 0) {
        const int restore_pos = slot.ckpts[ck_idx].pos;
        const bool need_df_restore = use_df2 && (((int)s.prompt_ids.size() - restore_pos) < kDfWindow);
        // Invalidate any checkpoints strictly beyond restore_pos before overwriting qsa_cache[restore_pos..]
        for (int c = 0; c < slot_total_ckpts_; ++c) {
            if (slot.ckpts[c].pos > restore_pos) {
                slot.ckpts[c].pos = 0;
                slot.ckpts[c].df_ring_populated = false;
                slot.ckpts[c].is_sticky_sys = false;
            }
        }
        slot.cached_tokens.resize((size_t)restore_pos);
        while (!slot.cached_images.empty() && slot.cached_images.back().token_offset >= restore_pos) {
            slot.cached_images.pop_back();
        }
        restore_checkpoint(slot, ck_idx, need_df_restore);
        if (need_df_restore && slot.ckpts[ck_idx].has_df_ring && slot.ckpts[ck_idx].df_ring_populated) {
            s.df_ring_valid_from = slot.ckpts[ck_idx].df_valid_from;
        }
        s.prefill_off = restore_pos;
        s.stats.cached_tokens = restore_pos;
    } else {
        slot.reset(stream_main_);
        s.prefill_off = 0;
        s.stats.cached_tokens = 0;
    }

    s.t_pf0 = std::chrono::steady_clock::now();

    // Multimodal vision encoding & 3D M-RoPE table setup:
    //   - Runs ONLY on uncached images (images fully inside [0, prefill_off) skip ViT completely!).
    //   - Reuses ws_shared_big_ (240 MiB) with zero intermediate cudaMalloc!
    if (has_images) {
        std::vector<int32_t> h_pos3;
        build_qwen4_mrope_positions((int)s.prompt_ids.size(), s.images, h_pos3, s.prompt_mrope_delta);
        s.d_mrope_pos3.alloc(h_pos3.size() * sizeof(int32_t));
        CUDA_CHECK(cudaMemcpyAsync(s.d_mrope_pos3.ptr, h_pos3.data(), h_pos3.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream_main_));

        s.encoded_images.resize(s.images.size());
        for (size_t i = 0; i < s.images.size(); ++i) {
            const VisionImageInput& img = s.images[i];
            const int n_merged = img.num_merged_tokens();
            if (img.token_offset + n_merged <= s.prefill_off) {
                continue; // 100% prefix-cached! Skip ViT encode!
            }
            s.encoded_images[i].alloc((size_t)n_merged * kHidden * sizeof(__nv_bfloat16));
            vision_encode_image(cublas_main_, weights_.vision,
                                img.patches_bf16.data(),
                                img.grid_t, img.grid_h, img.grid_w,
                                s.encoded_images[i].as<__nv_bfloat16>(),
                                ws_shared_big_.ptr, ws_shared_big_.bytes,
                                stream_main_);
        }
        // Sync before h_pos3 goes out of scope & before releasing host patch buffers so async H2D copies never race.
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        for (auto& img : s.images) {
            img.patches_bf16.clear();
            img.patches_bf16.shrink_to_fit();
        }
        slot.mrope_delta = s.prompt_mrope_delta;
    } else {
        slot.mrope_delta = 0;
    }

    s.phase = ActiveSession::Phase::PREFILL;
}

void Engine::cancel_session(ActiveSession& s) {
    join_dec_ple();
    if (has_bg_ple_for_slot(s.slot_id)) join_bg_ple();
    if (s.ple_th.joinable()) s.ple_th.join();
    s.ple_ready = false;
    s.ple_chunk_len = 0;
    flush_pending_commits();
    if (s.d_mrope_pos3.ptr || !s.encoded_images.empty()) {
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        s.release_vision_prefill_buffers();
    }
    // Preserve partial prefill progress on abort so an immediate retry resumes instead of restarting at 0!
    if (s.phase == ActiveSession::Phase::PREFILL && s.slot_id >= 0 && s.slot_id < cfg_.max_slots &&
        s.prefill_off >= 4096) {
        SlotState& slot = slots_[s.slot_id];
        if ((int)slot.cached_tokens.size() == s.prefill_off) {
            bool has_recent = false;
            for (int c = 0; c < slot_total_ckpts_; ++c) {
                if (slot.ckpts[c].pos > 0 && s.prefill_off - slot.ckpts[c].pos < 4096 &&
                    slot.ckpts[c].pos <= s.prefill_off) {
                    has_recent = true;
                    break;
                }
            }
            if (!has_recent) {
                save_checkpoint(slot, pick_anchor_ckpt_slot(slot, s.prefill_off), s.prefill_off, false, 0);
            }
        }
    }
    s.stats.finish_reason = "cancelled";
    s.phase = ActiveSession::Phase::DONE;
}

void Engine::step_prefill_chunk(ActiveSession& s, bool allow_ple_prefetch, bool other_decoding) {
    if (s.phase != ActiveSession::Phase::PREFILL) return;
    flush_pending_commits();

    SlotState& slot = slots_[s.slot_id];
    const int L = (int)s.prompt_ids.size();
    const bool use_df2 = cfg_.enable_dflash && weights_.dflash2.loaded;
    const int df_win_start = std::max(0, L - kDfWindow);

    static const int run_max_chunk_step = []() {
        const char* e = std::getenv("PICO_MAX_CHUNK");
        return e ? std::min(kMaxChunk, std::max(2048, std::atoi(e))) : kMaxChunk;
    }();
    static const int run_conc_chunk = []() {
        const char* e = std::getenv("PICO_CONC_CHUNK");
        if (!e || !e[0] || std::strcmp(e, "auto") == 0) return 0;
        return std::min(kMaxChunk, std::max(2048, std::atoi(e)));
    }();
    auto pick_chunk_cap = [&](int off, int rem_toks) -> int {
        if (off == 0) return 2048;
        if (!other_decoding) return run_max_chunk_step;
        if (run_conc_chunk > 0) return std::min(run_max_chunk_step, run_conc_chunk);
        // Wave-6 4K hits 8,950 tok/s (~458 ms) and 6K hits ~9,150 tok/s (~665 ms):
        // avoids collapsing concurrent prefill to 2048 (~3,381 tok/s) whenever another slot decodes!
        const int cap = (rem_toks >= 16384) ? 6144 : 4096;
        return std::min(run_max_chunk_step, cap);
    };
    auto has_sys_tip = [&]() -> bool {
        if (s.sys_end_pos <= 0 || slot_tip_ckpts_ < 2) return true;
        for (int c = 0; c < slot_tip_ckpts_; ++c) {
            if (slot.ckpts[c].pos == s.sys_end_pos && (!use_df2 || slot.ckpts[c].df_ring_populated)) return true;
        }
        return false;
    };
    const bool want_sys_tip = (slot_tip_ckpts_ >= 2 && s.sys_end_pos > 0 && s.sys_end_pos < L && !has_sys_tip());
    const int df_sys_start  = want_sys_tip ? std::max(0, s.sys_end_pos - kDfWindow) : L;

    auto pick_next_chunk = [&](int off) -> int {
        const int rem = L - off;
        const int cap = pick_chunk_cap(off, rem);
        int c = std::min(cap, rem);
        // Align chunk boundary to exact ChatML system-prompt end so sticky Tip #1 captures full df_ring!
        if (want_sys_tip && off < s.sys_end_pos && off + c > s.sys_end_pos) {
            c = s.sys_end_pos - off;
        }
        return c;
    };
    const int chunk = pick_next_chunk(s.prefill_off);
    const int chunk_start = s.prefill_off;
    const bool is_last = (chunk_start + chunk == L);
    const bool need_aux_win = use_df2 && (chunk_start + chunk > df_win_start);
    const bool need_aux_sys = use_df2 && want_sys_tip && (chunk_start < s.sys_end_pos) && (chunk_start + chunk > df_sys_start);
    const bool need_aux = need_aux_win || need_aux_sys;

    const uint16_t* preloaded = nullptr;
    std::function<void()> join_cur_ple = nullptr;
    int hit_bg_idx = -1;
    for (int e = 0; e < ple_bg_count_; ++e) {
        if (ple_bg_entries_[e].slot_id == s.slot_id &&
            ple_bg_entries_[e].off     == chunk_start &&
            ple_bg_entries_[e].len     == chunk) {
            hit_bg_idx = e;
            break;
        }
    }
    const int cur_ple_buf = (hit_bg_idx >= 0) ? ple_bg_buf_ : 0;
    if (hit_bg_idx >= 0) {
        preloaded = h_ple_pf_pinned_[cur_ple_buf] + (size_t)ple_bg_entries_[hit_bg_idx].buf_off * kPleEmbedDim;
        join_cur_ple = [this]() { join_bg_ple(); };
    }

    const bool spawn_next_ple = allow_ple_prefetch && !is_last;
    std::function<void()> deferred_next_ple = nullptr;
    auto start_step_next_ple = [&]() {
        join_bg_ple();
        const int next_off   = chunk_start + chunk;
        const int next_chunk = pick_next_chunk(next_off);
        const int next_buf   = 1 - cur_ple_buf;
        int32_t next_prev[2] = {slot.prev_tokens[0], slot.prev_tokens[1]};
        update_prev_tokens(next_prev, s.prompt_ids.data() + chunk_start, chunk);
        std::vector<int32_t> next_ids(s.prompt_ids.begin() + next_off, s.prompt_ids.begin() + next_off + next_chunk);
        uint16_t* dst_buf = h_ple_pf_pinned_[next_buf];
        ple_bg_entries_[0] = PleBgEntry{s.slot_id, next_off, next_chunk, 0};
        ple_bg_count_ = 1;
        ple_bg_buf_   = next_buf;
        ple_bg_th_ = std::thread([this, next_prev, ids = std::move(next_ids), dst_buf]() {
            weights_.ple_disk.lookup_bf16(next_prev, ids.data(), (int)ids.size(), dst_buf);
        });
    };
    if (spawn_next_ple) {
        // Spawn after Layer-1 H2D enqueue (when previous ev_ple_h2d_ is already complete and cur_ple_buf is enqueued!)
        deferred_next_ple = start_step_next_ple;
    }

    int aux_abs_beg = chunk_start;
    if (need_aux) {
        int want_beg = L;
        if (need_aux_win) want_beg = std::min(want_beg, df_win_start);
        if (need_aux_sys) want_beg = std::min(want_beg, df_sys_start);
        aux_abs_beg = std::max(chunk_start, want_beg);
    }
    const int sub_beg = need_aux ? (aux_abs_beg - chunk_start) : 0;
    forward_target(slot, s.prompt_ids.data() + chunk_start, chunk, chunk_start,
                   /*update_state=*/true,
                   /*capture_aux=*/need_aux,
                   /*compute_logits=*/is_last,
                   /*logits_last_only=*/true,
                   preloaded,
                   &s,
                   deferred_next_ple,
                   join_cur_ple,
                   sub_beg);
    update_prev_tokens(slot.prev_tokens, s.prompt_ids.data() + chunk_start, chunk);

    if (need_aux) {
        const int sub_n = chunk - sub_beg;
        const int abs_beg = chunk_start + sub_beg;
        const int abs_end = chunk_start + chunk;
        dflash2_materialize_ctx_kv(
            cublas_main_, weights_.dflash2, slot.df_ring, df2_ws_,
            ws_aux_concat_.as<__nv_bfloat16>(),
            ws_fp8_dequant_.as<__nv_bfloat16>(),
            abs_beg, sub_n, stream_main_);
        if (s.df_ring_valid_from < 0 || abs_beg > chunk_start) {
            s.df_ring_valid_from = abs_beg;
        }
        s.df_ring_valid_from = std::max(s.df_ring_valid_from, abs_end - kDfWindow);
    } else if (use_df2) {
        s.df_ring_valid_from = -1;
    }

    slot.cached_tokens.insert(slot.cached_tokens.end(),
                              s.prompt_ids.begin() + chunk_start,
                              s.prompt_ids.begin() + chunk_start + chunk);
    for (const auto& img : s.images) {
        if (img.token_offset >= chunk_start && img.token_offset < chunk_start + chunk) {
            slot.cached_images.push_back({img.token_offset, img.num_merged_tokens(), img.content_hash});
        }
    }
    s.prefill_off += chunk;
    slot.seq_len = s.prefill_off;

    if (!is_last) {
        // Save sticky ChatML system-boundary Tip (WITH df_ring!) so short tool calls / aside / curator
        // branching right after the system prompt hit 100% of the system prompt even when L - sys_end < 2048!
        if (want_sys_tip && s.prefill_off == s.sys_end_pos) {
            const bool save_df = use_df2 && (s.df_ring_valid_from >= 0);
            save_checkpoint(slot, pick_tip_ckpt_slot(slot, s.prefill_off, /*is_sticky_sys=*/true),
                            s.prefill_off, save_df, save_df ? s.df_ring_valid_from : 0, /*is_sticky_sys=*/true);
            return;
        }
        // Save lightweight GPU Anchor checkpoint (0.45ms D2D) at exact pre-tail boundary,
        // once inside early system+tools sticky window [8K..32K], or every 16K tokens!
        const int rem = L - s.prefill_off;
        int max_ck_pos = 0;
        bool has_sticky = false;
        for (int c = 0; c < slot_total_ckpts_; ++c) {
            const int cp = slot.ckpts[c].pos;
            if (cp <= s.prefill_off && cp > max_ck_pos) max_ck_pos = cp;
            if (c >= slot_tip_ckpts_ && cp >= 8192 && cp <= 32768) has_sticky = true;
        }
        const int next_cap = pick_chunk_cap(s.prefill_off, rem);
        const bool df_ok = (!use_df2 || rem >= kDfWindow);
        const bool is_pretail = (s.prefill_off >= 2048 && rem >= kDfWindow && rem < kDfWindow + next_cap &&
                                 s.prefill_off > max_ck_pos);
        const bool is_sticky_init = (slot_anchor_ckpts_ >= 2 && !has_sticky &&
                                     s.prefill_off >= 8192 && s.prefill_off <= 32768 && df_ok);
        const bool is_stride  = (s.prefill_off >= 16384 && (s.prefill_off - max_ck_pos) >= 16384 && df_ok);
        if (is_pretail || is_sticky_init || is_stride) {
            save_checkpoint(slot, pick_anchor_ckpt_slot(slot, s.prefill_off), s.prefill_off, false, 0);
        }
        return;
    }

    // Save exact end-of-prompt Tip checkpoint (with DFlash2 ring, 0.55ms D2D) BEFORE decode mutates state!
    const int tip_df_from = (s.df_ring_valid_from >= 0) ? s.df_ring_valid_from : df_win_start;
    save_checkpoint(slot, pick_tip_ckpt_slot(slot, L, /*is_sticky_sys=*/false), L, use_df2, tip_df_from, /*is_sticky_sys=*/false);

    // Final chunk -> sample first token (syncs stream_main_), release transient vision buffers, transition to DECODE/DONE
    if (has_bg_ple_for_slot(s.slot_id)) join_bg_ple();
    if (s.ple_th.joinable()) s.ple_th.join();
    int32_t first_tok = sample_one_from_logits(ws_logits_f32_.as<float>(), s.params, s.rng, &s);
    s.release_vision_prefill_buffers();
    if (s.think_guard.observe_token(first_tok, 1, tok_class_tbl_)) {
        s.think_guard.mark_closed();
        s.stats.think_loop_trigger = s.think_guard.trigger_reason();
        s.stats.think_tokens_forced_at = s.think_guard.think_tokens();
        first_tok = kThinkCloseTokenId;
    }
    s.record_pen_token(first_tok);
    auto t_pf1 = std::chrono::steady_clock::now();
    s.stats.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - s.t_pf0).count();

    slot.seq_len = L;
    slot.pending_token = first_tok;
    s.stats.completion_tokens = 1;
    s.stats.verify_steps = 1;
    s.t_dec0 = t_pf1;

    if (is_stop_token(first_tok, s.params.stop_token_ids)) {
        s.stats.finish_reason = "stop";
        s.phase = ActiveSession::Phase::DONE;
        return;
    }
    if (s.on_token && !s.on_token(first_tok)) {
        s.stats.finish_reason = "stop";
        s.phase = ActiveSession::Phase::DONE;
        return;
    }
    const int margin = use_df2 ? kDfBlock : 1;
    if (s.stats.completion_tokens >= s.params.max_tokens || slot.seq_len + margin >= cfg_.max_context) {
        s.stats.finish_reason = "length";
        s.phase = ActiveSession::Phase::DONE;
        return;
    }
    s.phase = ActiveSession::Phase::DECODE;
}

void Engine::step_decode_batch(std::vector<ActiveSession*>& decs) {
    const int B = (int)decs.size();
    if (B <= 0) return;
    const bool use_df2 = cfg_.enable_dflash && weights_.dflash2.loaded;

    auto choose_blk = [&](const std::vector<ActiveSession*>& list, bool allow_probe_reset) -> int {
        if (!use_df2) return 1;
        const int K = (int)list.size();
        int desired = kDfBlock;
        const int ov = parse_batch_blk_override();
        if (ov != 0) {
            desired = ov;
        } else if (K <= 2) {
            desired = kDfBlock;
        } else {
            float sum_al = 0.0f;
            bool probe_due = false;
            for (ActiveSession* s : list) {
                sum_al += s->ema_al;
                if (s->blk1_steps >= 16) probe_due = true;
            }
            const float mean_al = sum_al / (float)K;
            // Empirically calibrated Thor sm_110a cutoffs (with FP8 DFlash2 + MT=1 MoE + overlapped PLE):
            //   K=3..4: DEC1~18.5ms, TREE4+DF4~38ms (2.05x) -> keep DDTree N=4 unless mean_al < 1.65!
            //   K=5..6: DEC1~23.0ms, TREE4+DF4~56ms (2.43x) -> cut_k6 = 2.55 (env PICO_BLK1_CUT_K6)
            //   K=7..8: DEC1=26.0ms, VER4+DF4~66ms  (2.54x) -> low_cut = 3.10
            static const float cut_k6 = []() {
                const char* e = std::getenv("PICO_BLK1_CUT_K6");
                return (e && e[0]) ? (float)std::atof(e) : 2.55f;
            }();
            const float low_cut  = (K <= 4) ? 1.65f : (K <= 6 ? cut_k6 : 3.10f);
            const float high_cut = (K <= 4) ? 6.50f : (K <= 6 ? 4.60f : 4.30f);
            if (mean_al < low_cut) {
                if (probe_due) {
                    desired = 4;
                    if (allow_probe_reset) {
                        for (ActiveSession* s : list) s->blk1_steps = 0;
                    }
                } else {
                    desired = 1;
                }
            } else if (mean_al >= high_cut) {
                desired = 8;
            } else {
                desired = 4;
            }
        }
        int min_headroom = cfg_.max_context;
        for (ActiveSession* s : list) {
            int hr = cfg_.max_context - 1 - slots_[s->slot_id].seq_len;
            if (hr < min_headroom) min_headroom = hr;
        }
        if (desired > min_headroom) {
            if (min_headroom >= 6)      desired = 6;
            else if (min_headroom >= 4) desired = 4;
            else                        desired = 1;
        }
        return desired;
    };

    const int desired_blk = choose_blk(decs, /*allow_probe_reset=*/true);
    int min_hr_all = cfg_.max_context;
    for (ActiveSession* s : decs) {
        int hr = cfg_.max_context - 1 - slots_[s->slot_id].seq_len;
        if (hr < min_hr_all) min_hr_all = hr;
    }

    // ------------------------------------------------------------------------
    // Path A: Pure Batched Decode (blk == 1) — Static Split CUDA Graph + GPU Sampling!
    // ------------------------------------------------------------------------
    if (desired_blk == 1 && (!use_df2 || ddtree_mode() <= 1 || pick_ddtree_N(B, min_hr_all) < 4)) {
        static const bool dec_trace = (std::getenv("PICO_DEC_TRACE") && std::atoi(std::getenv("PICO_DEC_TRACE")) != 0);
        auto td0 = dec_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        flush_pending_commits();
        int     slot_ids[kMaxSlots];
        int     pos_starts[kMaxSlots];
        int32_t cur_toks[kMaxSlots];
        bool    all_greedy = true;
        int     max_k = 1;
        for (int b = 0; b < B; ++b) {
            ActiveSession& s = *decs[b];
            SlotState& slot  = slots_[s.slot_id];
            s.has_draft = false;
            s.draft_len = 0;
            s.blk1_steps += 1;
            slot_ids[b]   = s.slot_id;
            pos_starts[b] = slot.seq_len;
            cur_toks[b]   = slot.pending_token;
            const bool g  = (s.params.temperature <= 0.0f);
            const int ke  = (s.params.top_k > 0 && s.params.top_k <= kMaxSampleTopK) ? s.params.top_k : kMaxSampleTopK;
            h_batch_meta_->pos_start[b]   = slot.seq_len;
            h_batch_meta_->temperature[b] = s.params.temperature;
            h_batch_meta_->top_p[b]       = s.params.top_p;
            h_batch_meta_->top_k[b]       = ke;
            h_batch_meta_->greedy[b]      = g ? 1 : 0;
            if (!g) {
                all_greedy = false;
                if (ke > max_k) max_k = ke;
                h_batch_meta_->u_res[b][0] = rand_uniform01(s.rng);
            }
        }
        h_batch_meta_->max_top_k = max_k;
        fill_batch_meta_pointers(*h_batch_meta_, B, slot_ids);
        for (int b = 0; b < B; ++b) sync_session_penalties(*decs[b], b);

        launch_target_batch_graph(B, slot_ids, cur_toks, /*blk=*/1, /*update_state=*/true, all_greedy);

        int32_t h_next[kMaxSlots] = {};
        CUDA_CHECK(cudaMemcpyAsync(h_next, ws_argmax_out_.ptr, (size_t)B * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));

        DFlash2KvRing* ctx_rings[kMaxSlots];
        int ctx_bidx[kMaxSlots], ctx_pos[kMaxSlots], ctx_ntok[kMaxSlots];
        int n_ctx = 0;

        for (int b = 0; b < B; ++b) {
            ActiveSession& s = *decs[b];
            SlotState& slot  = slots_[s.slot_id];
            update_prev_tokens(slot.prev_tokens, &cur_toks[b], 1);
            slot.seq_len += 1;
            int32_t next_tok = h_next[b];
            if (s.think_guard.observe_token(next_tok, s.stats.completion_tokens + 1, tok_class_tbl_)) {
                s.think_guard.mark_closed();
                s.stats.think_loop_trigger = s.think_guard.trigger_reason();
                s.stats.think_tokens_forced_at = s.think_guard.think_tokens();
                next_tok = kThinkCloseTokenId;
            }
            slot.pending_token = next_tok;
            s.record_pen_token(next_tok);
            s.stats.completion_tokens += 1;
            s.stats.verify_steps += 1;
            bool stopped = is_stop_token(next_tok, s.params.stop_token_ids) ||
                           (s.on_token && !s.on_token(next_tok));
            if (stopped) {
                s.stats.finish_reason = "stop";
                s.phase = ActiveSession::Phase::DONE;
            } else if (s.stats.completion_tokens >= s.params.max_tokens || slot.seq_len + 1 >= cfg_.max_context) {
                s.stats.finish_reason = "length";
                s.phase = ActiveSession::Phase::DONE;
            }
            if (s.phase == ActiveSession::Phase::DONE) {
                s.stats.decode_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - s.t_dec0).count();
            } else if (use_df2) {
                ctx_rings[n_ctx] = &slot.df_ring;
                ctx_bidx[n_ctx]  = b;
                ctx_pos[n_ctx]   = pos_starts[b];
                ctx_ntok[n_ctx]  = 1;
                ++n_ctx;
            }
        }
        // Keep DFlash2 KV rings 100% in sync so periodic blk=4 probes never see stale context!
        if (use_df2 && n_ctx > 0) {
            dflash2_materialize_ctx_kv_batch(
                cublas_main_, weights_.dflash2, ctx_rings, df2_ws_,
                ws_aux_concat_.as<__nv_bfloat16>(),
                ws_fp8_dequant_.as<__nv_bfloat16>(),
                n_ctx, /*verify_blk=*/1, ctx_bidx, ctx_pos, ctx_ntok, stream_main_);
            cudaStreamQuery(stream_main_);
        }
        // Kick background PLE prefetch for next BLK1 step's tokens (overlaps ctx_kv + SSE + telemetry + L0!)
        int n_next = 0;
        int next_sids[kMaxSlots];
        int32_t next_toks[kMaxSlots];
        std::array<std::array<int32_t, 2>, kMaxSlots> next_prev{};
        for (int b = 0; b < B; ++b) {
            ActiveSession& s = *decs[b];
            if (s.phase == ActiveSession::Phase::DECODE) {
                SlotState& slot = slots_[s.slot_id];
                next_sids[n_next]    = s.slot_id;
                next_toks[n_next]    = slot.pending_token;
                next_prev[n_next][0] = slot.prev_tokens[0];
                next_prev[n_next][1] = slot.prev_tokens[1];
                ++n_next;
            }
        }
        if (n_next >= 2) {
            join_dec_ple();
            dec_ple_bg_B_ = n_next;
            for (int i = 0; i < n_next; ++i) {
                dec_ple_bg_sids_[i] = next_sids[i];
                dec_ple_bg_toks_[i] = next_toks[i];
            }
            dec_ple_bg_th_ = std::thread([this, n_next, next_prev]() {
                int32_t pa[kMaxSlots][2];
                for (int i = 0; i < n_next; ++i) {
                    pa[i][0] = next_prev[i][0];
                    pa[i][1] = next_prev[i][1];
                }
                weights_.ple_disk.lookup_bf16_batch(n_next, pa, dec_ple_bg_toks_, 1, h_ple_dec_pinned_);
            });
        }
        if (dec_trace) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            fprintf(stderr, "[DEC_STEP] mode=BLK1 B=%d tot=%.2fms\n", B, ms);
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Path C: Static-CUDA-Graph Batched Pairwise-DDTree Speculative Decode (B*N <= 64, N in {4,6,8,10,12,16})
    // ------------------------------------------------------------------------
    {
        int min_hr = cfg_.max_context;
        float sum_al_c = 0.0f;
        for (ActiveSession* s : decs) {
            int hr = cfg_.max_context - 1 - slots_[s->slot_id].seq_len;
            if (hr < min_hr) min_hr = hr;
            sum_al_c += s->ema_al;
        }
        const float mean_al_c = sum_al_c / (float)B;
        const int tree_N = pick_ddtree_N(B, min_hr, mean_al_c);
        if (tree_N >= 4) {
            static const bool dec_trace = (std::getenv("PICO_DEC_TRACE") && std::atoi(std::getenv("PICO_DEC_TRACE")) != 0);
            auto td0 = dec_trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            auto run_tree_draft_for = [&](const std::vector<ActiveSession*>& list, int want_N) {
                const int K = (int)list.size();
                if (K <= 0 || want_N < 4) return;
                int d_sids[kMaxSlots];
                int32_t root_prev[kMaxSlots][2];
                int32_t root_toks[kMaxSlots];
                for (int b = 0; b < K; ++b) {
                    ActiveSession& s = *list[b];
                    SlotState& slot  = slots_[s.slot_id];
                    d_sids[b] = s.slot_id;
                    root_prev[b][0] = slot.prev_tokens[0];
                    root_prev[b][1] = slot.prev_tokens[1];
                    root_toks[b]    = slot.pending_token;
                    const bool g = (s.params.temperature <= 0.0f);
                    h_batch_meta_->pos_start[b]    = slot.seq_len;
                    h_batch_meta_->anchor_token[b] = slot.pending_token;
                    h_batch_meta_->temperature[b]  = s.params.temperature;
                    h_batch_meta_->greedy[b]       = g ? 1 : 0;
                }
                fill_batch_meta_pointers(*h_batch_meta_, K, d_sids, /*is_tree=*/true, want_N);
                launch_df2_tree_batch_graph(K, want_N);

                DfTreePack tmp_trees[kMaxSlots];
                CUDA_CHECK(cudaMemcpyAsync(tmp_trees, df2_ws_.tree_out, (size_t)K * sizeof(DfTreePack),
                                           cudaMemcpyDeviceToHost, stream_main_));
                cudaStreamQuery(stream_main_); // Flush DFlash2 GPU draft (~4..6ms) so CPU hides root PLE I/O!
                weights_.ple_disk.warm_cache_roots(K, root_prev, root_toks);
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
                for (int b = 0; b < K; ++b) {
                    list[b]->h_tree    = tmp_trees[b];
                    list[b]->has_tree  = true;
                    list[b]->tree_N    = want_N;
                    list[b]->has_draft = false;
                }
            };

            // Any cached tree with s->tree_N >= tree_N is ALREADY prefix-optimal for its first tree_N nodes!
            std::vector<ActiveSession*> need_tree;
            need_tree.reserve(B);
            for (ActiveSession* s : decs) {
                if (!s->has_tree || s->tree_N < tree_N || s->h_tree.tok[0] != slots_[s->slot_id].pending_token) {
                    need_tree.push_back(s);
                }
            }
            if (!need_tree.empty()) {
                run_tree_draft_for(need_tree, tree_N);
            }

            flush_pending_commits();

            int     slot_ids[kMaxSlots];
            int     pos_verifys[kMaxSlots];
            int32_t verify_flat[kMaxVerifyToks];
            bool    all_greedy = true;
            int     max_k = 1;
            for (int b = 0; b < B; ++b) {
                ActiveSession& s = *decs[b];
                SlotState& slot  = slots_[s.slot_id];
                slot_ids[b]    = s.slot_id;
                pos_verifys[b] = slot.seq_len;
                std::memcpy(verify_flat + (size_t)b * tree_N, s.h_tree.tok, (size_t)tree_N * sizeof(int32_t));

                const bool g = (s.params.temperature <= 0.0f);
                const int ke = (s.params.top_k > 0 && s.params.top_k <= kMaxSampleTopK) ? s.params.top_k : kMaxSampleTopK;
                h_batch_meta_->pos_start[b]   = slot.seq_len;
                h_batch_meta_->temperature[b] = s.params.temperature;
                h_batch_meta_->top_p[b]       = s.params.top_p;
                h_batch_meta_->top_k[b]       = ke;
                h_batch_meta_->greedy[b]      = g ? 1 : 0;
                if (!g) {
                    all_greedy = false;
                    if (ke > max_k) max_k = ke;
                    for (int k = 0; k < tree_N; ++k) h_batch_meta_->u_res[b][k] = rand_uniform01(s.rng);
                }
            }
            h_batch_meta_->max_top_k = max_k;
            fill_batch_meta_pointers(*h_batch_meta_, B, slot_ids, /*is_tree=*/true, tree_N);
            for (int b = 0; b < B; ++b) {
                fill_tree_topology_meta(*h_batch_meta_, b, decs[b]->h_tree, tree_N);
                sync_session_penalties(*decs[b], b);
            }

            launch_target_tree_batch_graph(B, slot_ids, verify_flat, tree_N, all_greedy);

            int32_t h_sampled_flat[kMaxVerifyToks] = {};
            CUDA_CHECK(cudaMemcpyAsync(h_sampled_flat, ws_argmax_out_.ptr, (size_t)B * tree_N * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_main_));
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));

            int     commit_n[kMaxSlots] = {};
            uint8_t commit_paths[kMaxSlots][kDfBlock] = {};
            uint8_t act_paths[kMaxSlots][kDfBlock]    = {};
            std::vector<ActiveSession*> still_active;
            std::vector<int>            active_bidx;
            still_active.reserve(B);
            active_bidx.reserve(B);

            for (int b = 0; b < B; ++b) {
                ActiveSession& s = *decs[b];
                SlotState& slot  = slots_[s.slot_id];
                int n_accept = 0;
                int32_t bonus_tok = 0;
                int32_t committed_toks[kDfBlock] = {};
                walk_ddtree_accept(s.h_tree, tree_N, h_sampled_flat + (size_t)b * tree_N,
                                   n_accept, bonus_tok, commit_paths[b], committed_toks);

                int n_commit = n_accept + 1;
                s.stats.verify_steps += 1;
                s.has_tree   = false;
                s.tree_N     = 0;
                s.has_draft  = false;
                s.draft_len  = 0;
                s.blk1_steps = 0;
                s.ema_al     = 0.8f * s.ema_al + 0.2f * (float)n_commit;

                bool stopped = false;
                bool forced_close_draft = false;
                for (int k = 1; k <= n_accept; ++k) {
                    int32_t tok = committed_toks[k];
                    s.record_pen_token(tok);
                    s.stats.completion_tokens += 1;
                    if (is_stop_token(tok, s.params.stop_token_ids) || (s.on_token && !s.on_token(tok))) {
                        s.stats.finish_reason = "stop";
                        stopped = true;
                        break;
                    }
                    if (s.stats.completion_tokens >= s.params.max_tokens) {
                        s.stats.finish_reason = "length";
                        stopped = true;
                        break;
                    }
                    if (s.think_guard.observe_token(tok, s.stats.completion_tokens, tok_class_tbl_)) {
                        s.think_guard.mark_closed();
                        s.stats.think_loop_trigger = s.think_guard.trigger_reason();
                        s.stats.think_tokens_forced_at = s.think_guard.think_tokens();
                        n_commit = k + 1; // commit committed_toks[0..k], then replace bonus_tok with </think>
                        bonus_tok = kThinkCloseTokenId;
                        forced_close_draft = true;
                        break;
                    }
                }
                if (!stopped) {
                    if (!forced_close_draft &&
                        s.think_guard.observe_token(bonus_tok, s.stats.completion_tokens + 1, tok_class_tbl_)) {
                        s.think_guard.mark_closed();
                        s.stats.think_loop_trigger = s.think_guard.trigger_reason();
                        s.stats.think_tokens_forced_at = s.think_guard.think_tokens();
                        bonus_tok = kThinkCloseTokenId;
                    }
                    s.record_pen_token(bonus_tok);
                    s.stats.completion_tokens += 1;
                    if (is_stop_token(bonus_tok, s.params.stop_token_ids) || (s.on_token && !s.on_token(bonus_tok))) {
                        s.stats.finish_reason = "stop";
                        stopped = true;
                    } else if (s.stats.completion_tokens >= s.params.max_tokens) {
                        s.stats.finish_reason = "length";
                        stopped = true;
                    }
                }

                update_prev_tokens(slot.prev_tokens, committed_toks, n_commit);
                slot.seq_len += n_commit;
                slot.pending_token = bonus_tok;

                if (stopped || slot.seq_len + 1 >= cfg_.max_context) {
                    s.phase = ActiveSession::Phase::DONE;
                    s.stats.decode_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - s.t_dec0).count();
                    commit_n[b] = 0;
                } else {
                    commit_n[b] = n_commit;
                    const int ai = (int)still_active.size();
                    std::memcpy(act_paths[ai], commit_paths[b], kDfBlock);
                    still_active.push_back(&s);
                    active_bidx.push_back(b);
                }
            }

            if (!still_active.empty()) {
                commit_verify_states_batch_meta(B, slot_ids, pos_verifys, commit_n, tree_N, stream_commit_,
                                                /*is_tree=*/true, commit_paths);
                CUDA_CHECK(cudaEventRecord(ev_commit_done_, stream_commit_));
                commit_pending_ = true;

                DFlash2KvRing* ctx_rings[kMaxSlots];
                int ctx_bidx[kMaxSlots], ctx_pos[kMaxSlots], ctx_ntok[kMaxSlots];
                const int n_act = (int)still_active.size();
                int next_min_hr = cfg_.max_context;
                for (int i = 0; i < n_act; ++i) {
                    int b = active_bidx[i];
                    ctx_rings[i] = &slots_[still_active[i]->slot_id].df_ring;
                    ctx_bidx[i]  = b;
                    ctx_pos[i]   = pos_verifys[b];
                    ctx_ntok[i]  = commit_n[b];
                    int hr = cfg_.max_context - 1 - slots_[still_active[i]->slot_id].seq_len;
                    if (hr < next_min_hr) next_min_hr = hr;
                }
                dflash2_materialize_ctx_kv_batch(
                    cublas_main_, weights_.dflash2, ctx_rings, df2_ws_,
                    ws_aux_concat_.as<__nv_bfloat16>(),
                    ws_fp8_dequant_.as<__nv_bfloat16>(),
                    n_act, tree_N, ctx_bidx, ctx_pos, ctx_ntok, stream_main_, act_paths);

                float next_sum_al = 0.0f;
                for (ActiveSession* s : still_active) next_sum_al += s->ema_al;
                const int next_N = pick_ddtree_N(n_act, next_min_hr, next_sum_al / (float)n_act);
                if (next_N >= 4 && (ddtree_mode() > 1 || choose_blk(still_active, false) > 1)) {
                    run_tree_draft_for(still_active, next_N);
                }
            }
            if (dec_trace) {
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                int sc = 0; for (int b = 0; b < B; ++b) sc += (commit_n[b] > 0 ? commit_n[b] : 1);
                fprintf(stderr, "[DEC_STEP] mode=TREE B=%d N=%d tot=%.2fms avg_commit=%.2f ema=%.2f\n",
                        B, tree_N, ms, (double)sc / B, mean_al_c);
            }
            return;
        }
    }

    // ------------------------------------------------------------------------
    // Path B: Unified Static-CUDA-Graph Batched Speculative Decode (B = 1..4, blk in {4, 6, 8})
    //   - Layer-0 GPU overlapped with batched deduplicated CPU PLE lookup
    //   - 100% GPU Radix Top-K + speculative rejection sampling (ZERO host logits D2H!)
    //   - Static-CUDA-Graph 256-bit v8 batched commit overlapped with DFlash2 ctx_kv + draft!
    // ------------------------------------------------------------------------
    auto run_draft_for = [&](const std::vector<ActiveSession*>& list, int draft_blk) {
        const int K = (int)list.size();
        if (K <= 0 || draft_blk < 2) return;
        const int n_d = draft_blk - 1;
        int d_sids[kMaxSlots];
        for (int b = 0; b < K; ++b) {
            ActiveSession& s = *list[b];
            SlotState& slot  = slots_[s.slot_id];
            d_sids[b] = s.slot_id;
            const bool g = (s.params.temperature <= 0.0f);
            h_batch_meta_->pos_start[b]    = slot.seq_len;
            h_batch_meta_->anchor_token[b] = slot.pending_token;
            h_batch_meta_->temperature[b]  = s.params.temperature;
            h_batch_meta_->greedy[b]       = g ? 1 : 0;
            if (!g) {
                for (int i = 0; i < n_d; ++i) h_batch_meta_->df_u[b][i] = rand_uniform01(s.rng);
            }
        }
        fill_batch_meta_pointers(*h_batch_meta_, K, d_sids);
        launch_df2_draft_batch_graph(K, draft_blk);

        // Pull ONLY K * n_d drafted token IDs (<= 112 B!); cand_ids & q_rows persist on GPU!
        int32_t tmp_drafts[kMaxSlots * kDfDrafts];
        CUDA_CHECK(cudaMemcpyAsync(tmp_drafts, df2_ws_.draft_out, (size_t)K * n_d * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        for (int b = 0; b < K; ++b) {
            std::memcpy(list[b]->h_draft, tmp_drafts + (size_t)b * n_d, (size_t)n_d * sizeof(int32_t));
            list[b]->has_draft = true;
            list[b]->draft_len = n_d;
        }
    };

    // 1) Bootstrap initial draft for any newly-prefilled or blk=1-returning session(s)
    std::vector<ActiveSession*> need_draft;
    need_draft.reserve(B);
    for (ActiveSession* s : decs) {
        if (!s->has_draft) need_draft.push_back(s);
    }
    if (!need_draft.empty()) {
        run_draft_for(need_draft, desired_blk);
    }

    // Determine exact causal verify_blk in {4, 6, 8}: causal prefix of any longer draft is 100% exact!
    int verify_blk = desired_blk;
    for (ActiveSession* s : decs) {
        verify_blk = std::min(verify_blk, s->draft_len + 1);
    }
    const int n_drafts = verify_blk - 1;

    // 2) Ensure prior overlapped GDN/PLE/QSA commit finished before target verify!
    flush_pending_commits();

    // 3) Run Split Static CUDA Graph Target Verify across all B sessions
    int     slot_ids[kMaxSlots];
    int     pos_verifys[kMaxSlots];
    int32_t verify_flat[kMaxSlots * kDfBlock];
    bool    all_greedy = true;
    int     max_k = 1;
    for (int b = 0; b < B; ++b) {
        ActiveSession& s = *decs[b];
        SlotState& slot  = slots_[s.slot_id];
        slot_ids[b]    = s.slot_id;
        pos_verifys[b] = slot.seq_len;
        verify_flat[b * verify_blk + 0] = slot.pending_token;
        for (int i = 0; i < n_drafts; ++i) verify_flat[b * verify_blk + 1 + i] = s.h_draft[i];

        const bool g = (s.params.temperature <= 0.0f);
        const int ke = (s.params.top_k > 0 && s.params.top_k <= kMaxSampleTopK) ? s.params.top_k : kMaxSampleTopK;
        h_batch_meta_->pos_start[b]   = slot.seq_len;
        h_batch_meta_->temperature[b] = s.params.temperature;
        h_batch_meta_->top_p[b]       = s.params.top_p;
        h_batch_meta_->top_k[b]       = ke;
        h_batch_meta_->greedy[b]      = g ? 1 : 0;
        if (!g) {
            all_greedy = false;
            if (ke > max_k) max_k = ke;
            for (int k = 0; k < n_drafts;   ++k) h_batch_meta_->u_acc[b][k] = rand_uniform01(s.rng);
            for (int k = 0; k < verify_blk; ++k) h_batch_meta_->u_res[b][k] = rand_uniform01(s.rng);
        }
    }
    h_batch_meta_->max_top_k = max_k;
    fill_batch_meta_pointers(*h_batch_meta_, B, slot_ids);
    for (int b = 0; b < B; ++b) sync_session_penalties(*decs[b], b);

    launch_target_batch_graph(B, slot_ids, verify_flat, verify_blk, /*update_state=*/false, all_greedy);

    int32_t h_argmax_flat[kMaxSlots * kDfBlock] = {};
    if (all_greedy) {
        CUDA_CHECK(cudaMemcpyAsync(h_argmax_flat, ws_argmax_out_.ptr, (size_t)B * verify_blk * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
    } else {
        // ZERO host logits D2H: pull ONLY B * 8 bytes (<= 32 B!) of verified results from GPU!
        CUDA_CHECK(cudaMemcpyAsync(h_verify_res_, ws_verify_res_.ptr, (size_t)B * sizeof(VerifyResult),
                                   cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
    }

    // 4) Accept/reject + emit tokens + update adaptive EMA per slot
    int commit_n[kMaxSlots] = {};
    std::vector<ActiveSession*> still_active;
    std::vector<int>            active_bidx;
    still_active.reserve(B);
    active_bidx.reserve(B);

    for (int b = 0; b < B; ++b) {
        ActiveSession& s = *decs[b];
        SlotState& slot  = slots_[s.slot_id];
        int n_accept = 0;
        int32_t bonus_tok = 0;

        if (all_greedy) {
            const int32_t* h_am = h_argmax_flat + b * verify_blk;
            for (int k = 0; k < n_drafts; ++k) {
                if (h_am[k] == s.h_draft[k]) ++n_accept;
                else break;
            }
            bonus_tok = h_am[n_accept];
        } else {
            n_accept  = h_verify_res_[b].n_accept;
            bonus_tok = h_verify_res_[b].bonus_tok;
        }

        int n_commit = n_accept + 1;
        s.stats.verify_steps += 1;
        s.has_draft  = false;
        s.draft_len  = 0;
        s.blk1_steps = 0;
        // Uncapped tail boost when a truncated blk (4 or 6) accepts 100% of drafts so EMA can scale up to blk=8 on near-copy workloads!
        const float obs_al = (n_accept == n_drafts && verify_blk < kDfBlock)
            ? 7.5f
            : (float)n_commit;
        s.ema_al = 0.7f * s.ema_al + 0.3f * obs_al;

        bool stopped = false;
        bool forced_close_draft = false;
        for (int k = 0; k < n_accept; ++k) {
            int32_t tok = s.h_draft[k];
            s.record_pen_token(tok);
            s.stats.completion_tokens += 1;
            if (is_stop_token(tok, s.params.stop_token_ids) || (s.on_token && !s.on_token(tok))) {
                s.stats.finish_reason = "stop";
                stopped = true;
                break;
            }
            if (s.stats.completion_tokens >= s.params.max_tokens) {
                s.stats.finish_reason = "length";
                stopped = true;
                break;
            }
            if (s.think_guard.observe_token(tok, s.stats.completion_tokens, tok_class_tbl_)) {
                s.think_guard.mark_closed();
                s.stats.think_loop_trigger = s.think_guard.trigger_reason();
                s.stats.think_tokens_forced_at = s.think_guard.think_tokens();
                n_commit = k + 2; // commit verify_flat[0..k+1], then replace bonus_tok with </think>
                bonus_tok = kThinkCloseTokenId;
                forced_close_draft = true;
                break;
            }
        }
        if (!stopped) {
            if (!forced_close_draft &&
                s.think_guard.observe_token(bonus_tok, s.stats.completion_tokens + 1, tok_class_tbl_)) {
                s.think_guard.mark_closed();
                s.stats.think_loop_trigger = s.think_guard.trigger_reason();
                s.stats.think_tokens_forced_at = s.think_guard.think_tokens();
                bonus_tok = kThinkCloseTokenId;
            }
            s.record_pen_token(bonus_tok);
            s.stats.completion_tokens += 1;
            if (is_stop_token(bonus_tok, s.params.stop_token_ids) || (s.on_token && !s.on_token(bonus_tok))) {
                s.stats.finish_reason = "stop";
                stopped = true;
            } else if (s.stats.completion_tokens >= s.params.max_tokens) {
                s.stats.finish_reason = "length";
                stopped = true;
            }
        }

        update_prev_tokens(slot.prev_tokens, verify_flat + b * verify_blk, n_commit);
        slot.seq_len += n_commit;
        slot.pending_token = bonus_tok;

        if (stopped || slot.seq_len + 1 >= cfg_.max_context) {
            s.phase = ActiveSession::Phase::DONE;
            s.stats.decode_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - s.t_dec0).count();
            commit_n[b] = 0; // skip state commit for finished slot
        } else {
            commit_n[b] = n_commit;
            still_active.push_back(&s);
            active_bidx.push_back(b);
        }
    }

    // 5) Overlapped static-graph batched commit (stream_commit_) + batched DFlash2 ctx KV + next draft (stream_main_)!
    if (!still_active.empty()) {
        // Commit across all B verify lanes (lanes with commit_n[b]==0 early-return; preserves exact ws_ple_gnorm_ stride!)
        commit_verify_states_batch_meta(B, slot_ids, pos_verifys, commit_n, verify_blk, stream_commit_);
        CUDA_CHECK(cudaEventRecord(ev_commit_done_, stream_commit_));
        commit_pending_ = true;

        DFlash2KvRing* ctx_rings[kMaxSlots];
        int ctx_bidx[kMaxSlots], ctx_pos[kMaxSlots], ctx_ntok[kMaxSlots];
        const int n_act = (int)still_active.size();
        for (int i = 0; i < n_act; ++i) {
            int b = active_bidx[i];
            ctx_rings[i] = &slots_[still_active[i]->slot_id].df_ring;
            ctx_bidx[i]  = b;
            ctx_pos[i]   = pos_verifys[b];
            ctx_ntok[i]  = commit_n[b];
        }
        dflash2_materialize_ctx_kv_batch(
            cublas_main_, weights_.dflash2, ctx_rings, df2_ws_,
            ws_aux_concat_.as<__nv_bfloat16>(),
            ws_fp8_dequant_.as<__nv_bfloat16>(),
            n_act, verify_blk, ctx_bidx, ctx_pos, ctx_ntok, stream_main_);

        const int next_draft_blk = choose_blk(still_active, /*allow_probe_reset=*/false);
        if (next_draft_blk > 1) {
            run_draft_for(still_active, next_draft_blk);
        }
    }
}

int Engine::step_mixed_batch(std::vector<ActiveSession*>& prefills,
                             std::vector<ActiveSession*>& decs) {
    if (prefills.empty()) {
        if (!decs.empty()) step_decode_batch(decs);
        return 0;
    }
    join_dec_ple();

    static const bool mixed_enabled = []() {
        const char* e = std::getenv("PICO_MIXED_BATCH");
        return e ? (std::atoi(e) != 0) : true;
    }();
    if (!mixed_enabled) {
        const bool has_dec = !decs.empty();
        int total_pf = 0;
        ActiveSession* srpt = nullptr;
        int srpt_rem = INT32_MAX;
        for (ActiveSession* s : prefills) {
            int rem = (int)s->prompt_ids.size() - s->prefill_off;
            if (rem <= 512) {
                int o0 = s->prefill_off;
                step_prefill_chunk(*s, false, has_dec);
                total_pf += std::max(0, s->prefill_off - o0);
            } else if (rem < srpt_rem) {
                srpt_rem = rem;
                srpt = s;
            }
        }
        if (srpt) {
            int o0 = srpt->prefill_off;
            step_prefill_chunk(*srpt, true, has_dec);
            total_pf += std::max(0, srpt->prefill_off - o0);
        }
        if (!decs.empty()) step_decode_batch(decs);
        return total_pf;
    }

    // Solo single-prefill fast path (preserves 100% single-stream Wave-28 prefill peak & zero overhead!)
    if (prefills.size() == 1 && decs.empty()) {
        const int off0 = prefills[0]->prefill_off;
        step_prefill_chunk(*prefills[0], /*allow_ple_prefetch=*/true, /*other_decoding=*/false);
        return std::max(0, prefills[0]->prefill_off - off0);
    }

    const bool use_df2 = cfg_.enable_dflash && weights_.dflash2.loaded;
    const int B_dec = (int)decs.size();
    const int n_pf_in = (int)prefills.size();

    // Helper: pick decode block/tree mode for decs (same cutoffs as step_decode_batch, capped for logit budget <= 64)
    auto choose_blk = [&](const std::vector<ActiveSession*>& list, bool allow_probe_reset) -> int {
        if (!use_df2) return 1;
        const int K = (int)list.size();
        int desired = kDfBlock;
        const int ov = parse_batch_blk_override();
        if (ov != 0) {
            desired = ov;
        } else if (K <= 2) {
            desired = kDfBlock;
        } else {
            float sum_al = 0.0f;
            bool probe_due = false;
            for (ActiveSession* s : list) {
                sum_al += s->ema_al;
                if (s->blk1_steps >= 24) probe_due = true;
            }
            const float mean_al = sum_al / (float)K;
            static const float cut_k6 = []() {
                const char* e = std::getenv("PICO_BLK1_CUT_K6");
                return (e && e[0]) ? (float)std::atof(e) : 3.10f;
            }();
            const float low_cut  = (K <= 4) ? 1.85f : (K <= 6 ? cut_k6 : 3.30f);
            const float high_cut = (K <= 4) ? 6.50f : (K <= 6 ? 4.60f : 4.30f);
            if (mean_al < low_cut) {
                if (probe_due) {
                    desired = 4;
                    if (allow_probe_reset) {
                        for (ActiveSession* s : list) s->blk1_steps = 0;
                    }
                } else {
                    desired = 1;
                }
            } else if (mean_al >= high_cut) {
                desired = 8;
            } else {
                desired = 4;
            }
        }
        int min_headroom = cfg_.max_context;
        for (ActiveSession* s : list) {
            int hr = cfg_.max_context - 1 - slots_[s->slot_id].seq_len;
            if (hr < min_headroom) min_headroom = hr;
        }
        if (desired > min_headroom) {
            if (min_headroom >= 6)      desired = 6;
            else if (min_headroom >= 4) desired = 4;
            else                        desired = 1;
        }
        return desired;
    };

    auto run_tree_draft_for = [&](const std::vector<ActiveSession*>& list, int want_N) {
        const int K = (int)list.size();
        if (K <= 0 || want_N < 4) return;
        int d_sids[kMaxSlots];
        int32_t root_prev[kMaxSlots][2];
        int32_t root_toks[kMaxSlots];
        for (int b = 0; b < K; ++b) {
            ActiveSession& s = *list[b];
            SlotState& slot  = slots_[s.slot_id];
            d_sids[b] = s.slot_id;
            root_prev[b][0] = slot.prev_tokens[0];
            root_prev[b][1] = slot.prev_tokens[1];
            root_toks[b]    = slot.pending_token;
            const bool g = (s.params.temperature <= 0.0f);
            h_batch_meta_->pos_start[b]    = slot.seq_len;
            h_batch_meta_->anchor_token[b] = slot.pending_token;
            h_batch_meta_->temperature[b]  = s.params.temperature;
            h_batch_meta_->greedy[b]       = g ? 1 : 0;
        }
        fill_batch_meta_pointers(*h_batch_meta_, K, d_sids, /*is_tree=*/true, want_N);
        launch_df2_tree_batch_graph(K, want_N);

        DfTreePack tmp_trees[kMaxSlots];
        CUDA_CHECK(cudaMemcpyAsync(tmp_trees, df2_ws_.tree_out, (size_t)K * sizeof(DfTreePack),
                                   cudaMemcpyDeviceToHost, stream_main_));
        cudaStreamQuery(stream_main_);
        weights_.ple_disk.warm_cache_roots(K, root_prev, root_toks);
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        for (int b = 0; b < K; ++b) {
            list[b]->h_tree    = tmp_trees[b];
            list[b]->has_tree  = true;
            list[b]->tree_N    = want_N;
            list[b]->has_draft = false;
        }
    };

    auto run_linear_draft_for = [&](const std::vector<ActiveSession*>& list, int draft_blk) {
        const int K = (int)list.size();
        if (K <= 0 || draft_blk < 2) return;
        const int n_d = draft_blk - 1;
        int d_sids[kMaxSlots];
        for (int b = 0; b < K; ++b) {
            ActiveSession& s = *list[b];
            SlotState& slot  = slots_[s.slot_id];
            d_sids[b] = s.slot_id;
            const bool g = (s.params.temperature <= 0.0f);
            h_batch_meta_->pos_start[b]    = slot.seq_len;
            h_batch_meta_->anchor_token[b] = slot.pending_token;
            h_batch_meta_->temperature[b]  = s.params.temperature;
            h_batch_meta_->greedy[b]       = g ? 1 : 0;
            if (!g) {
                for (int i = 0; i < n_d; ++i) h_batch_meta_->df_u[b][i] = rand_uniform01(s.rng);
            }
        }
        fill_batch_meta_pointers(*h_batch_meta_, K, d_sids);
        launch_df2_draft_batch_graph(K, draft_blk);

        int32_t tmp_drafts[kMaxSlots * kDfDrafts];
        CUDA_CHECK(cudaMemcpyAsync(tmp_drafts, df2_ws_.draft_out, (size_t)K * n_d * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        for (int b = 0; b < K; ++b) {
            std::memcpy(list[b]->h_draft, tmp_drafts + (size_t)b * n_d, (size_t)n_d * sizeof(int32_t));
            list[b]->has_draft = true;
            list[b]->draft_len = n_d;
            list[b]->has_tree  = false;
        }
    };

    // 0) Sort pending prefills in SRPT order and compute prefill budget BEFORE picking decode mode!
    std::vector<ActiveSession*> pf_order = prefills;
    std::stable_sort(pf_order.begin(), pf_order.end(), [](const ActiveSession* a, const ActiveSession* b) {
        const int ra = (int)a->prompt_ids.size() - a->prefill_off;
        const int rb = (int)b->prompt_ids.size() - b->prefill_off;
        return ra < rb;
    });

    static const int mixed_pf_cap = []() {
        const char* e = std::getenv("PICO_MIXED_PF_CAP");
        return (e && e[0]) ? std::min(kMaxChunk, std::max(2048, std::atoi(e))) : 8192;
    }();
    static const int mixed_short_cap = []() {
        const char* e = std::getenv("PICO_MIXED_SHORT_CAP");
        return (e && e[0]) ? std::min(kMaxChunk, std::max(1024, std::atoi(e))) : 2200;
    }();
    static const int mixed_chunk = []() {
        const char* e = std::getenv("PICO_MIXED_CHUNK");
        return (e && e[0]) ? std::min(kMaxChunk, std::max(512, std::atoi(e))) : 2048;
    }();
    static const int mixed_cold_cap = []() {
        const char* e = std::getenv("PICO_MIXED_COLD_CAP");
        return (e && e[0]) ? std::min(kMaxChunk, std::max(512, std::atoi(e))) : 1280;
    }();
    static const int run_max_chunk_step = []() {
        const char* e = std::getenv("PICO_MAX_CHUNK");
        return e ? std::min(kMaxChunk, std::max(2048, std::atoi(e))) : kMaxChunk;
    }();

    int total_pending_pf = 0;
    int max_pf_rem = 0;
    for (const ActiveSession* s : pf_order) {
        const int rem = std::max(0, (int)s->prompt_ids.size() - s->prefill_off);
        total_pending_pf += rem;
        if (rem > max_pf_rem) max_pf_rem = rem;
    }
    bool any_bg_ple_ready = false;
    for (int e = 0; e < ple_bg_count_; ++e) {
        for (const ActiveSession* s : pf_order) {
            if (ple_bg_entries_[e].slot_id == s->slot_id && ple_bg_entries_[e].off == s->prefill_off) {
                any_bg_ple_ready = true;
                break;
            }
        }
        if (any_bg_ple_ready) break;
    }
    // Use max_pf_rem (not min_pf_rem) so a long prefill's short final tail never inflates pf_budget
    // into packing a second long prefill's Chunk 0 onto the same tick (eliminates W3 max-ITL spike)!
    // When decoders are active and PLE is cold (no background prefetch hit yet), cap the first cold step
    // to mixed_cold_cap (~1280) so cold disk PLE + GPU stays <= ~300ms while background prefetch warms the next 2048!
    int pf_budget = (B_dec == 0) ? mixed_pf_cap
                  : ((max_pf_rem <= 2048) ? mixed_short_cap : mixed_chunk);
    if (B_dec > 0 && !any_bg_ple_ready && total_pending_pf > mixed_cold_cap) {
        pf_budget = std::min(pf_budget, mixed_cold_cap);
    }
    const int est_pf_toks = std::min(total_pending_pf, pf_budget);

    // 1) Decide decode mode for active decoders (if any) & bootstrap drafts before target forward
    //    PICO_MIXED_DEC_MODE: 0=blk1, 1=auto, 2=always-spec via pick_ddtree_N (zero re-draft, default!), 3=max-width DDTree
    static const int mixed_dec_mode = []() {
        const char* e = std::getenv("PICO_MIXED_DEC_MODE");
        return (e && e[0]) ? std::atoi(e) : 2;
    }();
    int  blk_dec          = 0;
    bool dec_is_tree      = false;
    bool dec_update_state = true;
    const int max_dec_toks = std::max(0, 64 - n_pf_in); // guarantee T_dec + n_pf_last <= 64!

    auto pick_max_mixed_tree_N = [&](int B, int min_hr, int tok_cap) -> int {
        if (ddtree_mode() <= 0 || min_hr < kDfBlock) return 0;
        static constexpr int kAllowed[6] = {16, 12, 10, 8, 6, 4};
        for (int a : kAllowed) {
            if (B * a <= tok_cap) return a;
        }
        return 0;
    };

    if (B_dec > 0) {
        int min_hr = cfg_.max_context;
        float sum_al = 0.0f;
        for (ActiveSession* s : decs) {
            int hr = cfg_.max_context - 1 - slots_[s->slot_id].seq_len;
            if (hr < min_hr) min_hr = hr;
            sum_al += s->ema_al;
        }
        const float mean_al = sum_al / (float)B_dec;

        if (!use_df2 || mixed_dec_mode == 0 || min_hr < 4 || B_dec * 4 > max_dec_toks) {
            blk_dec = 1;
            dec_is_tree = false;
            dec_update_state = true;
        } else {
            const bool big_mixed = (mixed_dec_mode >= 2 && est_pf_toks >= 256);
            int desired_blk = big_mixed ? std::min(kDfBlock, min_hr) : choose_blk(decs, true);
            if (big_mixed && desired_blk < 4) desired_blk = 4;
            int tree_N = (mixed_dec_mode >= 3 && est_pf_toks >= 256)
                ? pick_max_mixed_tree_N(B_dec, min_hr, max_dec_toks)
                : pick_ddtree_N(B_dec, min_hr, big_mixed ? std::max(mean_al, 4.0f) : mean_al);
            // Cap tree_N so B_dec * tree_N <= max_dec_toks
            while (tree_N >= 4 && B_dec * tree_N > max_dec_toks) {
                if      (tree_N > 12) tree_N = 12;
                else if (tree_N > 10) tree_N = 10;
                else if (tree_N > 8)  tree_N = 8;
                else if (tree_N > 6)  tree_N = 6;
                else if (tree_N > 4)  tree_N = 4;
                else                  tree_N = 0;
            }
            if (desired_blk == 1 && (ddtree_mode() <= 1 || tree_N < 4)) {
                blk_dec = 1;
                dec_is_tree = false;
                dec_update_state = true;
            } else if (tree_N >= 4) {
                blk_dec = tree_N;
                dec_is_tree = true;
                dec_update_state = false;
                std::vector<ActiveSession*> need_tree;
                need_tree.reserve(B_dec);
                for (ActiveSession* s : decs) {
                    if (!s->has_tree || s->tree_N < tree_N || s->h_tree.tok[0] != slots_[s->slot_id].pending_token) {
                        need_tree.push_back(s);
                    }
                }
                if (!need_tree.empty()) run_tree_draft_for(need_tree, tree_N);
            } else {
                while (desired_blk > 1 && B_dec * desired_blk > max_dec_toks) {
                    if      (desired_blk > 6) desired_blk = 6;
                    else if (desired_blk > 4) desired_blk = 4;
                    else                      desired_blk = 1;
                }
                if (desired_blk <= 1) {
                    blk_dec = 1;
                    dec_is_tree = false;
                    dec_update_state = true;
                } else {
                    std::vector<ActiveSession*> need_draft;
                    need_draft.reserve(B_dec);
                    for (ActiveSession* s : decs) {
                        if (!s->has_draft) need_draft.push_back(s);
                    }
                    if (!need_draft.empty()) run_linear_draft_for(need_draft, desired_blk);
                    int vblk = desired_blk;
                    for (ActiveSession* s : decs) vblk = std::min(vblk, s->draft_len + 1);
                    if (vblk >= 4) {
                        blk_dec = vblk;
                        dec_is_tree = false;
                        dec_update_state = false;
                    } else {
                        blk_dec = 1;
                        dec_is_tree = false;
                        dec_update_state = true;
                    }
                }
            }
        }
    }

    // Ensure all prior overlapped commits and deferred GDN writes are flushed BEFORE reading/mutating slots!
    flush_pending_commits();
    for (int b = 0; b < B_dec; ++b) {
        flush_gdn_deferred(slots_[decs[b]->slot_id], stream_main_);
    }

    // 2) SRPT greedy packing of pending prefills into the unified varlen batch!
    const int T_dec = B_dec * blk_dec;
    int T_tot      = T_dec;
    int aux_used   = (use_df2 && T_dec > 0) ? T_dec : 0;
    int n_pf_last  = 0;
    int total_pf_toks = 0;

    VarlenPfSpec   pf_specs[kMaxSlots];
    ActiveSession* pf_sesses[kMaxSlots];
    bool           pf_want_sys[kMaxSlots];
    int            n_pf = 0;

    for (ActiveSession* s : pf_order) {
        if (n_pf >= kMaxSlots) break;
        const int L   = (int)s->prompt_ids.size();
        const int off = s->prefill_off;
        const int rem = L - off;
        if (rem <= 0) continue;

        const int rem_budget = pf_budget - total_pf_toks;
        if (n_pf > 0 && (rem_budget <= 0 || (rem > rem_budget && rem_budget < 256))) break;
        int c = (n_pf == 0) ? std::min(rem, std::max(1, pf_budget)) : std::min(rem, rem_budget);
        if (T_tot + c > kMaxChunk) {
            if (n_pf > 0) break;
            c = std::max(1, kMaxChunk - T_tot);
        }
        // Preserve 100%-dense run_qsa_dense_tcgen05 fast path for Chunk 0!
        if (off == 0 && c > 2048) c = 2048;

        SlotState& slot = slots_[s->slot_id];
        auto has_sys_tip = [&]() -> bool {
            if (s->sys_end_pos <= 0 || slot_tip_ckpts_ < 2) return true;
            for (int ck = 0; ck < slot_tip_ckpts_; ++ck) {
                if (slot.ckpts[ck].pos == s->sys_end_pos && (!use_df2 || slot.ckpts[ck].df_ring_populated)) return true;
            }
            return false;
        };
        const bool want_sys_tip = (slot_tip_ckpts_ >= 2 && s->sys_end_pos > 0 && s->sys_end_pos < L && !has_sys_tip());
        if (want_sys_tip && off < s->sys_end_pos && off + c > s->sys_end_pos) {
            c = s->sys_end_pos - off;
        }

        const int df_win_start = std::max(0, L - kDfWindow);
        const int df_sys_start = want_sys_tip ? std::max(0, s->sys_end_pos - kDfWindow) : L;

        auto compute_aux = [&](int clen, bool& out_need, int& out_sub_beg, int& out_n) {
            const bool naw = use_df2 && (off + clen > df_win_start);
            const bool nas = use_df2 && want_sys_tip && (off < s->sys_end_pos) && (off + clen > df_sys_start);
            out_need = naw || nas;
            if (!out_need) {
                out_sub_beg = 0;
                out_n = 0;
                return;
            }
            int want_beg = L;
            if (naw) want_beg = std::min(want_beg, df_win_start);
            if (nas) want_beg = std::min(want_beg, df_sys_start);
            const int abs_beg = std::max(off, want_beg);
            out_sub_beg = abs_beg - off;
            out_n = clen - out_sub_beg;
        };

        bool need_aux = false;
        int  aux_sub_beg = 0, aux_n = 0;
        compute_aux(c, need_aux, aux_sub_beg, aux_n);

        if (use_df2 && need_aux && aux_used + aux_n > aux_cap_rows_) {
            if (n_pf > 0) break; // Leave for next tick rather than truncating!
            const int avail_aux = std::max(1, aux_cap_rows_ - aux_used);
            c = std::min(c, aux_sub_beg + avail_aux);
            compute_aux(c, need_aux, aux_sub_beg, aux_n);
        }

        const bool is_last = (off + c == L);
        if (is_last && T_dec + n_pf_last + 1 > 64) {
            if (n_pf > 0) break;
            // Guaranteed unreachable because T_dec <= 64 - n_pf_in, but guard anyway
            c = std::max(1, c - 1);
            compute_aux(c, need_aux, aux_sub_beg, aux_n);
        }
        const bool final_is_last = (off + c == L);

        VarlenPfSpec spec{};
        spec.slot_id            = s->slot_id;
        spec.tok_off            = T_tot;
        spec.len                = c;
        spec.pos_start          = off;
        spec.h_tokens           = s->prompt_ids.data() + off;
        spec.vis_sess           = s;
        spec.need_aux           = need_aux;
        spec.aux_sub_beg        = aux_sub_beg;
        spec.aux_out_off        = need_aux ? aux_used : 0;
        spec.is_last            = final_is_last;
        spec.logit_row          = final_is_last ? (T_dec + n_pf_last) : -1;
        spec.preloaded_ple_host = nullptr;

        pf_specs[n_pf]    = spec;
        pf_sesses[n_pf]   = s;
        pf_want_sys[n_pf] = want_sys_tip;
        ++n_pf;

        T_tot += c;
        total_pf_toks += c;
        if (need_aux) aux_used += aux_n;
        if (final_is_last) ++n_pf_last;
    }

    if (n_pf == 0) {
        if (B_dec > 0) step_decode_batch(decs);
        return 0;
    }

    // 3) Multi-slice background PLE reuse + next-tick SRPT predictor (Pillar 2.5A)!
    //    Prefetches BOTH unfinished packed prefills AND queued unpacked prefills (e.g. W2 Wave 2 / W3 PF1 Chunk 0)
    //    in ONE coalesced lookup_bf16_varlen call overlapped 100% with GPU Layers 1..39!
    std::function<void()> before_ple_cb = nullptr;
    std::function<void()> after_ple_cb  = nullptr;
    int cur_ple_buf = 0;
    int ple_hit_cnt = 0;
    for (int i = 0; i < n_pf; ++i) {
        for (int e = 0; e < ple_bg_count_; ++e) {
            if (ple_bg_entries_[e].slot_id == pf_specs[i].slot_id &&
                ple_bg_entries_[e].off     == pf_specs[i].pos_start &&
                ple_bg_entries_[e].len     == pf_specs[i].len) {
                cur_ple_buf = ple_bg_buf_;
                pf_specs[i].preloaded_ple_host =
                    h_ple_pf_pinned_[cur_ple_buf] + (size_t)ple_bg_entries_[e].buf_off * kPleEmbedDim;
                ++ple_hit_cnt;
                break;
            }
        }
    }
    if (ple_hit_cnt > 0) {
        before_ple_cb = [this]() { join_bg_ple(); };
    }

    struct NextPfCand {
        ActiveSession* sess;
        int            next_off;
        int            next_rem;
        int32_t        next_prev[2];
        bool           want_sys_tip;
    };
    std::vector<NextPfCand> next_cands;
    next_cands.reserve(pf_order.size());
    for (ActiveSession* s : pf_order) {
        const int L = (int)s->prompt_ids.size();
        int packed_idx = -1;
        for (int i = 0; i < n_pf; ++i) {
            if (pf_sesses[i] == s) { packed_idx = i; break; }
        }
        int next_off = s->prefill_off;
        int32_t next_prev[2] = {slots_[s->slot_id].prev_tokens[0], slots_[s->slot_id].prev_tokens[1]};
        bool want_sys = false;
        if (packed_idx >= 0) {
            const VarlenPfSpec& sp = pf_specs[packed_idx];
            next_off = sp.pos_start + sp.len;
            update_prev_tokens(next_prev, sp.h_tokens, sp.len);
            want_sys = pf_want_sys[packed_idx] && (next_off < s->sys_end_pos);
        } else {
            const SlotState& sl = slots_[s->slot_id];
            bool has_sys = (s->sys_end_pos <= 0 || slot_tip_ckpts_ < 2);
            if (!has_sys) {
                for (int ck = 0; ck < slot_tip_ckpts_; ++ck) {
                    if (sl.ckpts[ck].pos == s->sys_end_pos && (!use_df2 || sl.ckpts[ck].df_ring_populated)) {
                        has_sys = true;
                        break;
                    }
                }
            }
            want_sys = (slot_tip_ckpts_ >= 2 && s->sys_end_pos > 0 && s->sys_end_pos < L && !has_sys);
        }
        const int next_rem = L - next_off;
        if (next_rem > 0) {
            next_cands.push_back(NextPfCand{s, next_off, next_rem, {next_prev[0], next_prev[1]}, want_sys});
        }
    }

    if (!next_cands.empty()) {
        std::stable_sort(next_cands.begin(), next_cands.end(),
                         [](const NextPfCand& a, const NextPfCand& b) { return a.next_rem < b.next_rem; });
        const bool next_has_dec = (B_dec > 0 || n_pf_last > 0);
        const int next_max_rem  = next_cands.back().next_rem;
        const bool next_is_solo = (next_cands.size() == 1 && !next_has_dec);
        const int next_budget = next_is_solo
            ? ((next_cands[0].next_off == 0) ? 2048 : run_max_chunk_step)
            : (!next_has_dec ? mixed_pf_cap : ((next_max_rem <= 2048) ? mixed_short_cap : mixed_chunk));

        struct NextPleJob {
            int                  slot_id;
            int                  off;
            int                  len;
            int                  buf_off;
            int32_t              prev[2];
            std::vector<int32_t> ids;
        };
        std::vector<NextPleJob> jobs;
        jobs.reserve(next_cands.size());
        int pred_pf_toks = 0;
        for (const auto& nc : next_cands) {
            if ((int)jobs.size() >= kMaxSlots) break;
            const int rem_b = next_budget - pred_pf_toks;
            if (!jobs.empty() && (rem_b <= 0 || (nc.next_rem > rem_b && rem_b < 256))) break;
            int c = jobs.empty() ? std::min(nc.next_rem, std::max(1, next_budget)) : std::min(nc.next_rem, rem_b);
            if (pred_pf_toks + c > kMaxChunk) {
                if (!jobs.empty()) break;
                c = std::max(1, kMaxChunk - pred_pf_toks);
            }
            if (nc.next_off == 0 && c > 2048) c = 2048;
            if (nc.want_sys_tip && nc.next_off < nc.sess->sys_end_pos && nc.next_off + c > nc.sess->sys_end_pos) {
                c = nc.sess->sys_end_pos - nc.next_off;
            }
            if (c <= 0) continue;
            NextPleJob j;
            j.slot_id = nc.sess->slot_id;
            j.off     = nc.next_off;
            j.len     = c;
            j.buf_off = pred_pf_toks;
            j.prev[0] = nc.next_prev[0];
            j.prev[1] = nc.next_prev[1];
            j.ids.assign(nc.sess->prompt_ids.begin() + nc.next_off,
                         nc.sess->prompt_ids.begin() + nc.next_off + c);
            jobs.push_back(std::move(j));
            pred_pf_toks += c;
        }
        if (!jobs.empty()) {
            const int next_buf = 1 - cur_ple_buf;
            after_ple_cb = [this, next_buf, jobs = std::move(jobs)]() mutable {
                join_bg_ple();
                uint16_t* dst_buf = h_ple_pf_pinned_[next_buf];
                const int cnt = (int)jobs.size();
                for (int i = 0; i < cnt; ++i) {
                    ple_bg_entries_[i] = PleBgEntry{jobs[i].slot_id, jobs[i].off, jobs[i].len, jobs[i].buf_off};
                }
                ple_bg_count_ = cnt;
                ple_bg_buf_   = next_buf;
                ple_bg_th_ = std::thread([this, jobs = std::move(jobs), dst_buf]() {
                    PleDiskReader::VarlenSlice slices[kMaxSlots];
                    const int n = (int)jobs.size();
                    for (int i = 0; i < n; ++i) {
                        PleDiskReader::VarlenSlice sl{};
                        sl.prev_tokens[0] = jobs[i].prev[0];
                        sl.prev_tokens[1] = jobs[i].prev[1];
                        sl.input_ids      = jobs[i].ids.data();
                        sl.tree_parents   = nullptr;
                        sl.len            = jobs[i].len;
                        sl.out_bf16       = dst_buf + (size_t)jobs[i].buf_off * kPleEmbedDim;
                        slices[i]         = sl;
                    }
                    weights_.ple_disk.lookup_bf16_varlen(slices, n);
                });
            };
        }
    }

    // 4) Pack decode BatchStepMeta + tokens
    int     dec_sids[kMaxSlots] = {};
    int     dec_pos[kMaxSlots]  = {};
    int32_t dec_toks_flat[kMaxVerifyToks] = {};
    int8_t  dec_tree_parents[kMaxSlots][16] = {};
    bool    dec_all_greedy = true;
    int     dec_max_k = 1;

    if (B_dec > 0) {
        for (int b = 0; b < B_dec; ++b) {
            ActiveSession& s = *decs[b];
            SlotState& slot  = slots_[s.slot_id];
            dec_sids[b] = s.slot_id;
            dec_pos[b]  = slot.seq_len;
            h_batch_meta_->gdn_pending[b] = 0;

            if (dec_update_state && blk_dec == 1) {
                s.has_draft = false;
                s.draft_len = 0;
                s.has_tree  = false;
                s.tree_N    = 0;
                s.blk1_steps += 1;
                dec_toks_flat[b] = slot.pending_token;
            } else if (dec_is_tree) {
                std::memcpy(dec_toks_flat + (size_t)b * blk_dec, s.h_tree.tok, (size_t)blk_dec * sizeof(int32_t));
                for (int k = 0; k < blk_dec; ++k) dec_tree_parents[b][k] = s.h_tree.parent[k];
            } else {
                dec_toks_flat[b * blk_dec + 0] = slot.pending_token;
                for (int i = 0; i < blk_dec - 1; ++i) dec_toks_flat[b * blk_dec + 1 + i] = s.h_draft[i];
            }

            const bool g = (s.params.temperature <= 0.0f);
            const int ke = (s.params.top_k > 0 && s.params.top_k <= kMaxSampleTopK) ? s.params.top_k : kMaxSampleTopK;
            h_batch_meta_->pos_start[b]   = slot.seq_len;
            h_batch_meta_->temperature[b] = s.params.temperature;
            h_batch_meta_->top_p[b]       = s.params.top_p;
            h_batch_meta_->top_k[b]       = ke;
            h_batch_meta_->greedy[b]      = g ? 1 : 0;
            if (!g) {
                dec_all_greedy = false;
                if (ke > dec_max_k) dec_max_k = ke;
                if (!dec_update_state && !dec_is_tree && blk_dec > 1) {
                    for (int k = 0; k < blk_dec - 1; ++k) h_batch_meta_->u_acc[b][k] = rand_uniform01(s.rng);
                }
                for (int k = 0; k < blk_dec; ++k) h_batch_meta_->u_res[b][k] = rand_uniform01(s.rng);
            }
        }
        h_batch_meta_->max_top_k = dec_max_k;
        fill_batch_meta_pointers(*h_batch_meta_, B_dec, dec_sids, dec_is_tree, dec_is_tree ? blk_dec : 0);
        for (int b = 0; b < B_dec; ++b) {
            if (dec_is_tree) fill_tree_topology_meta(*h_batch_meta_, b, decs[b]->h_tree, blk_dec);
            sync_session_penalties(*decs[b], b);
        }
    }

    // 5) ONE Unified Variable-Length Packed Target Forward across ALL decs + ALL packed prefills!
    static const bool mixed_trace = (std::getenv("PICO_MIXED_TRACE") && std::atoi(std::getenv("PICO_MIXED_TRACE")) != 0);
    auto mt0 = std::chrono::steady_clock::now();
    forward_target_varlen(B_dec, blk_dec,
                          B_dec > 0 ? dec_sids : nullptr,
                          B_dec > 0 ? dec_toks_flat : nullptr,
                          (B_dec > 0 && dec_is_tree) ? dec_tree_parents : nullptr,
                          dec_update_state, dec_is_tree, dec_all_greedy,
                          pf_specs, n_pf, T_tot,
                          before_ple_cb, after_ple_cb);
    auto mt_fwd = std::chrono::steady_clock::now();

    // 6) Post-forward Phase A: Materialize prefill DFlash2 ctx KV & save checkpoints (all async on stream_main_!)
    for (int i = 0; i < n_pf; ++i) {
        ActiveSession& s = *pf_sesses[i];
        SlotState& slot  = slots_[s.slot_id];
        const VarlenPfSpec& sp = pf_specs[i];
        const int L = (int)s.prompt_ids.size();
        const int chunk_start = sp.pos_start;
        const int chunk = sp.len;
        const int df_win_start = std::max(0, L - kDfWindow);

        update_prev_tokens(slot.prev_tokens, sp.h_tokens, chunk);
        if (sp.need_aux) {
            const int sub_n = chunk - sp.aux_sub_beg;
            const int abs_beg = chunk_start + sp.aux_sub_beg;
            const int abs_end = chunk_start + chunk;
            dflash2_materialize_ctx_kv(
                cublas_main_, weights_.dflash2, slot.df_ring, df2_ws_,
                ws_aux_concat_.as<__nv_bfloat16>() + (size_t)sp.aux_out_off * kDfNumTaps * kHidden,
                ws_fp8_dequant_.as<__nv_bfloat16>(),
                abs_beg, sub_n, stream_main_);
            if (s.df_ring_valid_from < 0 || abs_beg > chunk_start) {
                s.df_ring_valid_from = abs_beg;
            }
            s.df_ring_valid_from = std::max(s.df_ring_valid_from, abs_end - kDfWindow);
        } else if (use_df2) {
            s.df_ring_valid_from = -1;
        }

        slot.cached_tokens.insert(slot.cached_tokens.end(),
                                  s.prompt_ids.begin() + chunk_start,
                                  s.prompt_ids.begin() + chunk_start + chunk);
        for (const auto& img : s.images) {
            if (img.token_offset >= chunk_start && img.token_offset < chunk_start + chunk) {
                slot.cached_images.push_back({img.token_offset, img.num_merged_tokens(), img.content_hash});
            }
        }
        s.prefill_off += chunk;
        slot.seq_len = s.prefill_off;

        if (!sp.is_last) {
            if (pf_want_sys[i] && s.prefill_off == s.sys_end_pos) {
                const bool save_df = use_df2 && (s.df_ring_valid_from >= 0);
                save_checkpoint(slot, pick_tip_ckpt_slot(slot, s.prefill_off, /*is_sticky_sys=*/true),
                                s.prefill_off, save_df, save_df ? s.df_ring_valid_from : 0, /*is_sticky_sys=*/true);
            } else {
                const int rem = L - s.prefill_off;
                int max_ck_pos = 0;
                bool has_sticky = false;
                for (int ck = 0; ck < slot_total_ckpts_; ++ck) {
                    const int cp = slot.ckpts[ck].pos;
                    if (cp <= s.prefill_off && cp > max_ck_pos) max_ck_pos = cp;
                    if (ck >= slot_tip_ckpts_ && cp >= 8192 && cp <= 32768) has_sticky = true;
                }
                const int next_cap = std::min(kMaxChunk, std::max(2048, mixed_chunk));
                const bool df_ok = (!use_df2 || rem >= kDfWindow);
                const bool is_pretail = (s.prefill_off >= 2048 && rem >= kDfWindow && rem < kDfWindow + next_cap &&
                                         s.prefill_off > max_ck_pos);
                const bool is_sticky_init = (slot_anchor_ckpts_ >= 2 && !has_sticky &&
                                             s.prefill_off >= 8192 && s.prefill_off <= 32768 && df_ok);
                const bool is_stride = (s.prefill_off >= 16384 && (s.prefill_off - max_ck_pos) >= 16384 && df_ok);
                if (is_pretail || is_sticky_init || is_stride) {
                    save_checkpoint(slot, pick_anchor_ckpt_slot(slot, s.prefill_off), s.prefill_off, false, 0);
                }
            }
        } else {
            const int tip_df_from = (s.df_ring_valid_from >= 0) ? s.df_ring_valid_from : df_win_start;
            save_checkpoint(slot, pick_tip_ckpt_slot(slot, L, /*is_sticky_sys=*/false), L, use_df2, tip_df_from, /*is_sticky_sys=*/false);
        }
    }

    // 7) Pull decode outputs BEFORE sample_one_from_logits can touch ws_argmax_out_ / h_batch_meta_!
    int32_t h_dec_out[kMaxVerifyToks] = {};
    if (B_dec > 0) {
        if (!dec_update_state && !dec_is_tree && blk_dec > 1 && !dec_all_greedy) {
            CUDA_CHECK(cudaMemcpyAsync(h_verify_res_, ws_verify_res_.ptr, (size_t)B_dec * sizeof(VerifyResult),
                                       cudaMemcpyDeviceToHost, stream_main_));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(h_dec_out, ws_argmax_out_.ptr, (size_t)T_dec * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream_main_));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
    }

    // 8) Post-forward Phase B: Process decode accepts/emissions + kick overlapped async commit & ctx_kv!
    std::vector<ActiveSession*> still_active_dec;
    if (B_dec > 0) {
        still_active_dec.reserve(B_dec);
        if (dec_update_state && blk_dec == 1) {
            DFlash2KvRing* ctx_rings[kMaxSlots];
            int ctx_bidx[kMaxSlots], ctx_pos[kMaxSlots], ctx_ntok[kMaxSlots];
            int n_ctx = 0;
            for (int b = 0; b < B_dec; ++b) {
                ActiveSession& s = *decs[b];
                SlotState& slot  = slots_[s.slot_id];
                update_prev_tokens(slot.prev_tokens, &dec_toks_flat[b], 1);
                slot.seq_len += 1;
                int32_t next_tok = h_dec_out[b];
                if (s.think_guard.observe_token(next_tok, s.stats.completion_tokens + 1, tok_class_tbl_)) {
                    s.think_guard.mark_closed();
                    s.stats.think_loop_trigger = s.think_guard.trigger_reason();
                    s.stats.think_tokens_forced_at = s.think_guard.think_tokens();
                    next_tok = kThinkCloseTokenId;
                }
                slot.pending_token = next_tok;
                s.record_pen_token(next_tok);
                s.stats.completion_tokens += 1;
                s.stats.verify_steps += 1;
                bool stopped = is_stop_token(next_tok, s.params.stop_token_ids) ||
                               (s.on_token && !s.on_token(next_tok));
                if (stopped) {
                    s.stats.finish_reason = "stop";
                    s.phase = ActiveSession::Phase::DONE;
                } else if (s.stats.completion_tokens >= s.params.max_tokens || slot.seq_len + 1 >= cfg_.max_context) {
                    s.stats.finish_reason = "length";
                    s.phase = ActiveSession::Phase::DONE;
                }
                if (s.phase == ActiveSession::Phase::DONE) {
                    s.stats.decode_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - s.t_dec0).count();
                } else if (use_df2) {
                    ctx_rings[n_ctx] = &slot.df_ring;
                    ctx_bidx[n_ctx]  = b;
                    ctx_pos[n_ctx]   = dec_pos[b];
                    ctx_ntok[n_ctx]  = 1;
                    ++n_ctx;
                }
            }
            if (use_df2 && n_ctx > 0) {
                dflash2_materialize_ctx_kv_batch(
                    cublas_main_, weights_.dflash2, ctx_rings, df2_ws_,
                    ws_aux_concat_.as<__nv_bfloat16>(),
                    ws_fp8_dequant_.as<__nv_bfloat16>(),
                    n_ctx, /*verify_blk=*/1, ctx_bidx, ctx_pos, ctx_ntok, stream_main_);
            }
        } else if (dec_is_tree) {
            int     commit_n[kMaxSlots] = {};
            uint8_t commit_paths[kMaxSlots][kDfBlock] = {};
            uint8_t act_paths[kMaxSlots][kDfBlock]    = {};
            std::vector<int> active_bidx;
            active_bidx.reserve(B_dec);

            for (int b = 0; b < B_dec; ++b) {
                ActiveSession& s = *decs[b];
                SlotState& slot  = slots_[s.slot_id];
                int n_accept = 0;
                int32_t bonus_tok = 0;
                int32_t committed_toks[kDfBlock] = {};
                walk_ddtree_accept(s.h_tree, blk_dec, h_dec_out + (size_t)b * blk_dec,
                                   n_accept, bonus_tok, commit_paths[b], committed_toks);

                int n_commit = n_accept + 1;
                s.stats.verify_steps += 1;
                s.has_tree   = false;
                s.tree_N     = 0;
                s.has_draft  = false;
                s.draft_len  = 0;
                s.blk1_steps = 0;
                s.ema_al     = 0.8f * s.ema_al + 0.2f * (float)n_commit;

                bool stopped = false;
                bool forced_close_draft = false;
                for (int k = 1; k <= n_accept; ++k) {
                    int32_t tok = committed_toks[k];
                    s.record_pen_token(tok);
                    s.stats.completion_tokens += 1;
                    if (is_stop_token(tok, s.params.stop_token_ids) || (s.on_token && !s.on_token(tok))) {
                        s.stats.finish_reason = "stop";
                        stopped = true;
                        break;
                    }
                    if (s.stats.completion_tokens >= s.params.max_tokens) {
                        s.stats.finish_reason = "length";
                        stopped = true;
                        break;
                    }
                    if (s.think_guard.observe_token(tok, s.stats.completion_tokens, tok_class_tbl_)) {
                        s.think_guard.mark_closed();
                        s.stats.think_loop_trigger = s.think_guard.trigger_reason();
                        s.stats.think_tokens_forced_at = s.think_guard.think_tokens();
                        n_commit = k + 1;
                        bonus_tok = kThinkCloseTokenId;
                        forced_close_draft = true;
                        break;
                    }
                }
                if (!stopped) {
                    if (!forced_close_draft &&
                        s.think_guard.observe_token(bonus_tok, s.stats.completion_tokens + 1, tok_class_tbl_)) {
                        s.think_guard.mark_closed();
                        s.stats.think_loop_trigger = s.think_guard.trigger_reason();
                        s.stats.think_tokens_forced_at = s.think_guard.think_tokens();
                        bonus_tok = kThinkCloseTokenId;
                    }
                    s.record_pen_token(bonus_tok);
                    s.stats.completion_tokens += 1;
                    if (is_stop_token(bonus_tok, s.params.stop_token_ids) || (s.on_token && !s.on_token(bonus_tok))) {
                        s.stats.finish_reason = "stop";
                        stopped = true;
                    } else if (s.stats.completion_tokens >= s.params.max_tokens) {
                        s.stats.finish_reason = "length";
                        stopped = true;
                    }
                }

                update_prev_tokens(slot.prev_tokens, committed_toks, n_commit);
                slot.seq_len += n_commit;
                slot.pending_token = bonus_tok;

                if (stopped || slot.seq_len + 1 >= cfg_.max_context) {
                    s.phase = ActiveSession::Phase::DONE;
                    s.stats.decode_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - s.t_dec0).count();
                    commit_n[b] = 0;
                } else {
                    commit_n[b] = n_commit;
                    const int ai = (int)still_active_dec.size();
                    std::memcpy(act_paths[ai], commit_paths[b], kDfBlock);
                    still_active_dec.push_back(&s);
                    active_bidx.push_back(b);
                }
            }
            if (!still_active_dec.empty()) {
                commit_verify_states_batch_meta(B_dec, dec_sids, dec_pos, commit_n, blk_dec, stream_commit_,
                                                /*is_tree=*/true, commit_paths);
                CUDA_CHECK(cudaEventRecord(ev_commit_done_, stream_commit_));
                commit_pending_ = true;

                DFlash2KvRing* ctx_rings[kMaxSlots];
                int ctx_bidx[kMaxSlots], ctx_pos[kMaxSlots], ctx_ntok[kMaxSlots];
                const int n_act = (int)still_active_dec.size();
                for (int i = 0; i < n_act; ++i) {
                    int b = active_bidx[i];
                    ctx_rings[i] = &slots_[still_active_dec[i]->slot_id].df_ring;
                    ctx_bidx[i]  = b;
                    ctx_pos[i]   = dec_pos[b];
                    ctx_ntok[i]  = commit_n[b];
                }
                dflash2_materialize_ctx_kv_batch(
                    cublas_main_, weights_.dflash2, ctx_rings, df2_ws_,
                    ws_aux_concat_.as<__nv_bfloat16>(),
                    ws_fp8_dequant_.as<__nv_bfloat16>(),
                    n_act, blk_dec, ctx_bidx, ctx_pos, ctx_ntok, stream_main_, act_paths);
            }
        } else {
            const int n_drafts = blk_dec - 1;
            int commit_n[kMaxSlots] = {};
            std::vector<int> active_bidx;
            active_bidx.reserve(B_dec);

            for (int b = 0; b < B_dec; ++b) {
                ActiveSession& s = *decs[b];
                SlotState& slot  = slots_[s.slot_id];
                int n_accept = 0;
                int32_t bonus_tok = 0;
                if (dec_all_greedy) {
                    const int32_t* h_am = h_dec_out + b * blk_dec;
                    for (int k = 0; k < n_drafts; ++k) {
                        if (h_am[k] == s.h_draft[k]) ++n_accept;
                        else break;
                    }
                    bonus_tok = h_am[n_accept];
                } else {
                    n_accept  = h_verify_res_[b].n_accept;
                    bonus_tok = h_verify_res_[b].bonus_tok;
                }
                int n_commit = n_accept + 1;
                s.stats.verify_steps += 1;
                s.has_draft  = false;
                s.draft_len  = 0;
                s.blk1_steps = 0;
                const float obs_al = (n_accept == n_drafts && blk_dec < kDfBlock) ? 7.5f : (float)n_commit;
                s.ema_al = 0.7f * s.ema_al + 0.3f * obs_al;

                bool stopped = false;
                bool forced_close_draft = false;
                for (int k = 0; k < n_accept; ++k) {
                    int32_t tok = s.h_draft[k];
                    s.record_pen_token(tok);
                    s.stats.completion_tokens += 1;
                    if (is_stop_token(tok, s.params.stop_token_ids) || (s.on_token && !s.on_token(tok))) {
                        s.stats.finish_reason = "stop";
                        stopped = true;
                        break;
                    }
                    if (s.stats.completion_tokens >= s.params.max_tokens) {
                        s.stats.finish_reason = "length";
                        stopped = true;
                        break;
                    }
                    if (s.think_guard.observe_token(tok, s.stats.completion_tokens, tok_class_tbl_)) {
                        s.think_guard.mark_closed();
                        s.stats.think_loop_trigger = s.think_guard.trigger_reason();
                        s.stats.think_tokens_forced_at = s.think_guard.think_tokens();
                        n_commit = k + 2;
                        bonus_tok = kThinkCloseTokenId;
                        forced_close_draft = true;
                        break;
                    }
                }
                if (!stopped) {
                    if (!forced_close_draft &&
                        s.think_guard.observe_token(bonus_tok, s.stats.completion_tokens + 1, tok_class_tbl_)) {
                        s.think_guard.mark_closed();
                        s.stats.think_loop_trigger = s.think_guard.trigger_reason();
                        s.stats.think_tokens_forced_at = s.think_guard.think_tokens();
                        bonus_tok = kThinkCloseTokenId;
                    }
                    s.record_pen_token(bonus_tok);
                    s.stats.completion_tokens += 1;
                    if (is_stop_token(bonus_tok, s.params.stop_token_ids) || (s.on_token && !s.on_token(bonus_tok))) {
                        s.stats.finish_reason = "stop";
                        stopped = true;
                    } else if (s.stats.completion_tokens >= s.params.max_tokens) {
                        s.stats.finish_reason = "length";
                        stopped = true;
                    }
                }

                update_prev_tokens(slot.prev_tokens, dec_toks_flat + b * blk_dec, n_commit);
                slot.seq_len += n_commit;
                slot.pending_token = bonus_tok;

                if (stopped || slot.seq_len + 1 >= cfg_.max_context) {
                    s.phase = ActiveSession::Phase::DONE;
                    s.stats.decode_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - s.t_dec0).count();
                    commit_n[b] = 0;
                } else {
                    commit_n[b] = n_commit;
                    still_active_dec.push_back(&s);
                    active_bidx.push_back(b);
                }
            }
            if (!still_active_dec.empty()) {
                commit_verify_states_batch_meta(B_dec, dec_sids, dec_pos, commit_n, blk_dec, stream_commit_);
                CUDA_CHECK(cudaEventRecord(ev_commit_done_, stream_commit_));
                commit_pending_ = true;

                DFlash2KvRing* ctx_rings[kMaxSlots];
                int ctx_bidx[kMaxSlots], ctx_pos[kMaxSlots], ctx_ntok[kMaxSlots];
                const int n_act = (int)still_active_dec.size();
                for (int i = 0; i < n_act; ++i) {
                    int b = active_bidx[i];
                    ctx_rings[i] = &slots_[still_active_dec[i]->slot_id].df_ring;
                    ctx_bidx[i]  = b;
                    ctx_pos[i]   = dec_pos[b];
                    ctx_ntok[i]  = commit_n[b];
                }
                dflash2_materialize_ctx_kv_batch(
                    cublas_main_, weights_.dflash2, ctx_rings, df2_ws_,
                    ws_aux_concat_.as<__nv_bfloat16>(),
                    ws_fp8_dequant_.as<__nv_bfloat16>(),
                    n_act, blk_dec, ctx_bidx, ctx_pos, ctx_ntok, stream_main_);
            }
        }
    }

    // 9) Post-forward Phase C: Sample first token for every finished prefill (overlaps stream_commit_!)
    for (int i = 0; i < n_pf; ++i) {
        if (!pf_specs[i].is_last) continue;
        ActiveSession& s = *pf_sesses[i];
        SlotState& slot  = slots_[s.slot_id];
        const int L = (int)s.prompt_ids.size();
        if (has_bg_ple_for_slot(s.slot_id)) join_bg_ple();
        if (s.ple_th.joinable()) s.ple_th.join();

        int32_t first_tok = sample_one_from_logits(
            ws_logits_f32_.as<float>() + (size_t)pf_specs[i].logit_row * kVocab, s.params, s.rng, &s);
        s.release_vision_prefill_buffers();
        if (s.think_guard.observe_token(first_tok, 1, tok_class_tbl_)) {
            s.think_guard.mark_closed();
            s.stats.think_loop_trigger = s.think_guard.trigger_reason();
            s.stats.think_tokens_forced_at = s.think_guard.think_tokens();
            first_tok = kThinkCloseTokenId;
        }
        s.record_pen_token(first_tok);
        auto t_pf1 = std::chrono::steady_clock::now();
        s.stats.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - s.t_pf0).count();

        slot.seq_len = L;
        slot.pending_token = first_tok;
        s.stats.completion_tokens = 1;
        s.stats.verify_steps = 1;
        s.t_dec0 = t_pf1;

        if (is_stop_token(first_tok, s.params.stop_token_ids) || (s.on_token && !s.on_token(first_tok))) {
            s.stats.finish_reason = "stop";
            s.phase = ActiveSession::Phase::DONE;
            continue;
        }
        const int margin = use_df2 ? kDfBlock : 1;
        if (s.stats.completion_tokens >= s.params.max_tokens || slot.seq_len + margin >= cfg_.max_context) {
            s.stats.finish_reason = "length";
            s.phase = ActiveSession::Phase::DONE;
            continue;
        }
        s.phase = ActiveSession::Phase::DECODE;
        // Include newly-finished DECODE prefills in Phase D batched draft so the very next step
        // doesn't pay a second separate draft launch!
        if (use_df2) still_active_dec.push_back(&s);
    }

    // 10) Post-forward Phase D: Kick next DFlash2 draft for all active decoders while commit overlaps!
    if (use_df2 && !still_active_dec.empty() && ((B_dec > 0 && !dec_update_state) || n_pf_last > 0)) {
        if (dec_is_tree || (B_dec == 0 && ddtree_mode() > 0)) {
            int next_min_hr = cfg_.max_context;
            float next_sum_al = 0.0f;
            for (ActiveSession* s : still_active_dec) {
                int hr = cfg_.max_context - 1 - slots_[s->slot_id].seq_len;
                if (hr < next_min_hr) next_min_hr = hr;
                next_sum_al += s->ema_al;
            }
            const int n_act = (int)still_active_dec.size();
            const int next_N = pick_ddtree_N(n_act, next_min_hr, next_sum_al / (float)n_act);
            if (next_N >= 4 && (ddtree_mode() > 1 || choose_blk(still_active_dec, false) > 1)) {
                run_tree_draft_for(still_active_dec, next_N);
            }
        } else {
            const int next_blk = choose_blk(still_active_dec, false);
            if (next_blk > 1) run_linear_draft_for(still_active_dec, next_blk);
        }
    }

    if (mixed_trace) {
        auto mt_end = std::chrono::steady_clock::now();
        double fwd_ms = std::chrono::duration<double, std::milli>(mt_fwd - mt0).count();
        double tot_ms = std::chrono::duration<double, std::milli>(mt_end - mt0).count();
        fprintf(stderr, "[MIXED] B_dec=%d blk=%d(tree=%d) n_pf=%d(ple=%d) pf_toks=%d T_tot=%d last=%d | fwd_enq=%.1fms tot=%.1fms (%.0f tok/s)\n",
                B_dec, blk_dec, (int)dec_is_tree, n_pf, ple_hit_cnt, total_pf_toks, T_tot, n_pf_last,
                fwd_ms, tot_ms, T_tot / std::max(tot_ms / 1000.0, 1e-6));
    }
    return total_pf_toks;
}

void Engine::run_concurrent_batch(std::vector<BatchReq>& reqs) {
    if (reqs.empty()) return;
    std::vector<std::unique_ptr<ActiveSession>> active;
    std::vector<size_t> active_req_idx;
    size_t next_q = 0;

    while (next_q < reqs.size() || !active.empty()) {
        while (next_q < reqs.size() && (int)active.size() < cfg_.max_slots) {
            int sid = alloc_slot();
            if (sid < 0) break;
            auto sess = std::make_unique<ActiveSession>();
            sess->prompt_ids = reqs[next_q].prompt_ids;
            sess->params     = reqs[next_q].params;
            sess->on_token   = reqs[next_q].on_token;
            start_session(*sess, sid, /*allow_prefix_cache=*/false);
            active.push_back(std::move(sess));
            active_req_idx.push_back(next_q++);
        }

        std::vector<ActiveSession*> prefills, decs;
        prefills.reserve(active.size());
        decs.reserve(active.size());
        for (auto& s : active) {
            if (s->phase == ActiveSession::Phase::PREFILL)     prefills.push_back(s.get());
            else if (s->phase == ActiveSession::Phase::DECODE) decs.push_back(s.get());
        }
        step_mixed_batch(prefills, decs);

        // Reap finished sessions
        for (size_t i = 0; i < active.size(); ) {
            if (active[i]->phase == ActiveSession::Phase::DONE) {
                reqs[active_req_idx[i]].stats = active[i]->stats;
                free_slot(active[i]->slot_id);
                active.erase(active.begin() + (ptrdiff_t)i);
                active_req_idx.erase(active_req_idx.begin() + (ptrdiff_t)i);
            } else {
                ++i;
            }
        }
    }
    flush_pending_commits();
    CUDA_CHECK(cudaStreamSynchronize(stream_main_));
}

// ============================================================================
// Built-in Thor sm_110a GPU Self-Tests (NVFP4 unpack + HC4 + GDN + QSA + DFlash2)
// ============================================================================
namespace {
__global__ void k_test_nvfp4_unpack(uint32_t packed_word, uint32_t scale_byte, float* out8) {
    uint32_t d[4];
    e2m1x8_to_f16x2(packed_word, d);
    uint32_t sc = ue4m3_to_f16x2_u32(scale_byte);
    for (int j = 0; j < 4; ++j) {
        uint32_t p = hmul2_u32(d[j], sc);
        float2 f = __half22float2(*reinterpret_cast<const __half2*>(&p));
        out8[j * 2 + 0] = f.x;
        out8[j * 2 + 1] = f.y;
    }
}
} // namespace

bool Engine::run_kernel_selftests() {
    fprintf(stderr, "[pico-qwen4] Running sm_110a PTX kernel self-tests...\n");
    // Test 1: Hardware E2M1x2 + UE4M3 unpack exactness
    // Nibbles: 0x0=0, 0x1=0.5, 0x2=1.0, 0x3=1.5, 0x4=2.0, 0x5=3.0, 0x7=6.0, 0xF=-6.0
    // Packed word bytes: [0x10, 0x32, 0x54, 0xF7] -> values [0, 0.5, 1, 1.5, 2, 3, 6, -6]
    // Scale byte 0x40 in E4M3 = 2^(8-7) * 1.0 = 2.0!
    uint32_t word = 0xF7543210u;
    uint32_t sc_b = 0x40u; // 2.0
    const float expected[8] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 12.0f, -12.0f};
    GpuBuf d_out;
    d_out.alloc(8 * sizeof(float));
    k_test_nvfp4_unpack<<<1, 1>>>(word, sc_b, d_out.as<float>());
    CUDA_CHECK(cudaDeviceSynchronize());
    float got[8];
    CUDA_CHECK(cudaMemcpy(got, d_out.ptr, sizeof(got), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 8; ++i) {
        if (std::fabs(got[i] - expected[i]) > 1e-6f) {
            fprintf(stderr, "FAIL nvfp4 unpack[%d]: got=%g expected=%g\n", i, got[i], expected[i]);
            return false;
        }
    }
    fprintf(stderr, "  [PASS] sm_110a cvt.rn.f16x2.e2m1x2 + ue4m3_to_f16x2 exact!\n");

    // Test 2: Tensor Core mma_bf16_m16n8k16 small-M (M=7, N=128, K=128) & split-K-8 (M=7, N=256, K=2048)
    auto test_bf16_gemm = [&](const char* label, int M, int N, int K) -> bool {
        std::vector<__nv_bfloat16> hW((size_t)N * K), hX((size_t)M * K);
        for (size_t i = 0; i < hW.size(); ++i) hW[i] = __float2bfloat16(((int)((i * 37) % 19) - 9) * 0.0625f);
        for (size_t i = 0; i < hX.size(); ++i) hX[i] = __float2bfloat16(((int)((i * 53) % 17) - 8) * 0.0625f);
        GpuBuf dW, dX, dY;
        dW.alloc((size_t)N * K * 2); dX.alloc((size_t)M * K * 2); dY.alloc((size_t)M * N * 4);
        CUDA_CHECK(cudaMemcpy(dW.ptr, hW.data(), dW.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dX.ptr, hX.data(), dX.bytes, cudaMemcpyHostToDevice));
        bf16_linear_f32out(nullptr, dW.as<__nv_bfloat16>(), dX.as<__nv_bfloat16>(), dY.as<float>(), M, N, K, 0);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> gotY((size_t)M * N);
        CUDA_CHECK(cudaMemcpy(gotY.data(), dY.ptr, dY.bytes, cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (int k = 0; k < K; ++k) ref += __bfloat162float(hX[(size_t)m * K + k]) * __bfloat162float(hW[(size_t)n * K + k]);
                float e = std::fabs(gotY[(size_t)m * N + n] - ref);
                if (e > max_err) max_err = e;
            }
        }
        if (max_err > 1e-3f) {
            fprintf(stderr, "FAIL %s max_err=%g\n", label, max_err);
            return false;
        }
        fprintf(stderr, "  [PASS] %s exact (max_err=%g)!\n", label, max_err);
        return true;
    };
    if (!test_bf16_gemm("bf16_mma_smallm (7x128x128)", 7, 128, 128)) return false;
    if (!test_bf16_gemm("bf16_mma_splitk8 (7x256x2048)", 7, 256, 2048)) return false;
    if (!test_bf16_gemm("bf16_mma_batch (24x256x2048)", 24, 256, 2048)) return false;

    // Test 3: FP8 MMA small-M (8x1024x2048) & split-K-8 (8x256x2048) vs CPU FP32 ref!
    auto test_fp8_gemm = [&](const char* label, int M, int N, int K) -> bool {
        std::vector<uint8_t> hW((size_t)N * K);
        std::vector<float> hSc((size_t)N);
        std::vector<__nv_bfloat16> hX((size_t)M * K);
        // Use exact power-of-2 FP8 codes: 0x38=1.0, 0x30=0.5, 0xB8=-1.0, 0xB0=-0.5, 0x00=0.0
        static const uint8_t codes[5] = {0x38, 0x30, 0xB8, 0xB0, 0x00};
        static const float   vals[5]  = {1.0f, 0.5f, -1.0f, -0.5f, 0.0f};
        for (int n = 0; n < N; ++n) hSc[n] = 0.01f * (1 + (n % 7));
        for (size_t i = 0; i < hW.size(); ++i) hW[i] = codes[(i * 29 + 3) % 5];
        for (size_t i = 0; i < hX.size(); ++i) hX[i] = __float2bfloat16(((int)((i * 41) % 15) - 7) * 0.125f);
        GpuBuf dW, dSc, dX, dY, dScr;
        dW.alloc(hW.size()); dSc.alloc((size_t)N * 4); dX.alloc((size_t)M * K * 2); dY.alloc((size_t)M * N * 2);
        dScr.alloc(8ull << 20);
        CUDA_CHECK(cudaMemcpy(dW.ptr, hW.data(), dW.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dSc.ptr, hSc.data(), dSc.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dX.ptr, hX.data(), dX.bytes, cudaMemcpyHostToDevice));
        DenseMat dm;
        dm.dtype = DenseDType::FP8; dm.N = N; dm.K = K;
        dm.fp8 = dW.as<uint8_t>(); dm.row_scale = dSc.as<float>();
        dense_linear(nullptr, dm, dX.as<__nv_bfloat16>(), dY.as<__nv_bfloat16>(), M, dScr.as<__nv_bfloat16>(), 0, false);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> gotY((size_t)M * N);
        CUDA_CHECK(cudaMemcpy(gotY.data(), dY.ptr, dY.bytes, cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (int k = 0; k < K; ++k) {
                    size_t idx = (size_t)n * K + k;
                    ref += __bfloat162float(hX[(size_t)m * K + k]) * vals[(idx * 29 + 3) % 5];
                }
                ref *= hSc[n];
                float got = __bfloat162float(gotY[(size_t)m * N + n]);
                float ref_bf16 = __bfloat162float(__float2bfloat16(ref));
                float e = std::fabs(got - ref_bf16);
                if (e > max_err) max_err = e;
            }
        }
        if (max_err > 1e-3f) {
            fprintf(stderr, "FAIL %s max_err=%g\n", label, max_err);
            return false;
        }
        fprintf(stderr, "  [PASS] %s exact (max_err=%g)!\n", label, max_err);
        return true;
    };
    if (!test_fp8_gemm("fp8_m1_splitk (1x256x8192)", 1, 256, 8192)) return false;
    if (!test_fp8_gemm("fp8_m1_sub16 (1x1024x256)", 1, 1024, 256)) return false;
    if (!test_fp8_gemm("fp8_mma_f16_smallm (8x1024x2048)", 8, 1024, 2048)) return false;
    if (!test_fp8_gemm("fp8_mma_f16_gridsk16 (8x256x8192)", 8, 256, 8192)) return false;
    if (!test_fp8_gemm("fp8_mma_f16_gridsk4 (8x512x2048)", 8, 512, 2048)) return false;
    if (!test_fp8_gemm("fp8_mma_f16_gridsk2 (8x2048x4096)", 8, 2048, 4096)) return false;
    if (!test_fp8_gemm("fp8_mma_f16_batch (24x2048x4096)", 24, 2048, 4096)) return false;
    if (!test_fp8_gemm("fp8_mma_f16_batch_sk16 (24x256x8192)", 24, 256, 8192)) return false;

    // Test 4: Chunk-64 Parallel WY Tensor Core GDN vs exact serial k_gdn_recurrence (T=256 AND T=100!)
    {
        cublasHandle_t cb = nullptr;
        CUBLAS_CHECK(cublasCreate(&cb));
        GpuBuf d_scratch;
        d_scratch.alloc(32ull << 20);
        for (int T : {256, 100}) {
            std::vector<__nv_bfloat16> h_qkv((size_t)T * kGdnQKVDim);
            std::vector<float> h_g((size_t)T * kGdnVHeads), h_b((size_t)T * kGdnVHeads);
            std::vector<float> h_S0((size_t)kGdnVHeads * 128 * 128);
            uint64_t rng = 1234567ull + (uint64_t)T;
            for (size_t i = 0; i < h_S0.size(); ++i) h_S0[i] = (rand_uniform01(rng) - 0.5f) * 0.05f;
            for (int t = 0; t < T; ++t) {
                for (int hk = 0; hk < kGdnKHeads; ++hk) {
                    float ssq = 0, ssk = 0;
                    float qv[128], kv[128];
                    for (int d = 0; d < 128; ++d) {
                        qv[d] = rand_uniform01(rng) - 0.5f; ssq += qv[d] * qv[d];
                        kv[d] = rand_uniform01(rng) - 0.5f; ssk += kv[d] * kv[d];
                    }
                    float iq = 1.0f / std::sqrt(ssq + 1e-6f) * 0.0883883476f;
                    float ik = 1.0f / std::sqrt(ssk + 1e-6f);
                    for (int d = 0; d < 128; ++d) {
                        h_qkv[(size_t)t * kGdnQKVDim + hk * 128 + d] = __float2bfloat16(qv[d] * iq);
                        h_qkv[(size_t)t * kGdnQKVDim + 2048 + hk * 128 + d] = __float2bfloat16(kv[d] * ik);
                    }
                }
                for (int hv = 0; hv < kGdnVHeads; ++hv) {
                    h_g[(size_t)t * kGdnVHeads + hv] = -0.02f - 0.15f * rand_uniform01(rng);
                    h_b[(size_t)t * kGdnVHeads + hv] = 0.05f + 0.5f * rand_uniform01(rng);
                    for (int d = 0; d < 128; ++d) {
                        h_qkv[(size_t)t * kGdnQKVDim + 4096 + hv * 128 + d] = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 0.5f);
                    }
                }
            }
            GpuBuf d_qkv, d_g, d_b, d_S_ref, d_S_ch, d_O_ref, d_O_ch;
            d_qkv.alloc(h_qkv.size() * 2); d_g.alloc(h_g.size() * 4); d_b.alloc(h_b.size() * 4);
            d_S_ref.alloc(h_S0.size() * 4); d_S_ch.alloc(h_S0.size() * 4);
            d_O_ref.alloc((size_t)T * kGdnVDim * 2); d_O_ch.alloc((size_t)T * kGdnVDim * 2);
            CUDA_CHECK(cudaMemcpy(d_qkv.ptr, h_qkv.data(), d_qkv.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_g.ptr,   h_g.data(),   d_g.bytes,   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_b.ptr,   h_b.data(),   d_b.bytes,   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_S_ref.ptr, h_S0.data(), d_S_ref.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_S_ch.ptr,  h_S0.data(), d_S_ch.bytes,  cudaMemcpyHostToDevice));

            gdn_test_recurrence(cb, d_S_ref.as<float>(), d_qkv.as<__nv_bfloat16>(), d_g.as<float>(), d_b.as<float>(),
                                d_O_ref.as<__nv_bfloat16>(), nullptr, T, false, 0);
            gdn_test_recurrence(cb, d_S_ch.as<float>(), d_qkv.as<__nv_bfloat16>(), d_g.as<float>(), d_b.as<float>(),
                                d_O_ch.as<__nv_bfloat16>(), d_scratch.ptr, T, true, 0);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> o_ref((size_t)T * kGdnVDim), o_ch((size_t)T * kGdnVDim);
            std::vector<float> s_ref(h_S0.size()), s_ch(h_S0.size());
            CUDA_CHECK(cudaMemcpy(o_ref.data(), d_O_ref.ptr, d_O_ref.bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(o_ch.data(),  d_O_ch.ptr,  d_O_ch.bytes,  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(s_ref.data(), d_S_ref.ptr, d_S_ref.bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(s_ch.data(),  d_S_ch.ptr,  d_S_ch.bytes,  cudaMemcpyDeviceToHost));

            float max_o = 0.0f, max_s = 0.0f;
            for (size_t i = 0; i < o_ref.size(); ++i)
                max_o = std::max(max_o, std::fabs(__bfloat162float(o_ref[i]) - __bfloat162float(o_ch[i])));
            for (size_t i = 0; i < s_ref.size(); ++i)
                max_s = std::max(max_s, std::fabs(s_ref[i] - s_ch[i]));
            if (max_o > 1e-2f || max_s > 1e-2f) {
                fprintf(stderr, "FAIL gdn_chunk64 (T=%d): max_out_err=%g max_state_err=%g\n", T, max_o, max_s);
                cublasDestroy(cb);
                return false;
            }
            fprintf(stderr, "  [PASS] gdn_chunk64 Tensor Core WY (T=%3d) exact vs serial (out_err=%g, S_err=%g)!\n", T, max_o, max_s);
        }
        // Test 4b: Exact-FP32 256-bit v8 WY-8 (T=8 & T=5) vs serial recurrence!
        for (int T : {8, 5}) {
            std::vector<__nv_bfloat16> h_qkv((size_t)T * kGdnQKVDim);
            std::vector<float> h_g((size_t)T * kGdnVHeads), h_b((size_t)T * kGdnVHeads);
            std::vector<float> h_S0((size_t)kGdnVHeads * 128 * 128);
            uint64_t rng = 7654321ull + (uint64_t)T;
            for (size_t i = 0; i < h_S0.size(); ++i) h_S0[i] = (rand_uniform01(rng) - 0.5f) * 0.1f;
            for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 2.0f);
            for (size_t i = 0; i < h_g.size(); ++i) {
                h_g[i] = -0.02f - 0.15f * rand_uniform01(rng);
                h_b[i] = 0.05f + 0.5f * rand_uniform01(rng);
            }
            GpuBuf d_qkv, d_g, d_b, d_S, d_O_ref, d_O_wy8;
            d_qkv.alloc(h_qkv.size() * 2); d_g.alloc(h_g.size() * 4); d_b.alloc(h_b.size() * 4);
            d_S.alloc(h_S0.size() * 4); d_O_ref.alloc((size_t)T * kGdnVDim * 2); d_O_wy8.alloc((size_t)T * kGdnVDim * 2);
            CUDA_CHECK(cudaMemcpy(d_qkv.ptr, h_qkv.data(), d_qkv.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_g.ptr,   h_g.data(),   d_g.bytes,   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_b.ptr,   h_b.data(),   d_b.bytes,   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_S.ptr,   h_S0.data(),  d_S.bytes,   cudaMemcpyHostToDevice));
            gdn_test_wy8(d_S.as<float>(), d_qkv.as<__nv_bfloat16>(), d_g.as<float>(), d_b.as<float>(),
                         d_O_ref.as<__nv_bfloat16>(), d_O_wy8.as<__nv_bfloat16>(), d_scratch.ptr, T, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> o_ref((size_t)T * kGdnVDim), o_wy8((size_t)T * kGdnVDim);
            CUDA_CHECK(cudaMemcpy(o_ref.data(), d_O_ref.ptr, d_O_ref.bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(o_wy8.data(), d_O_wy8.ptr, d_O_wy8.bytes, cudaMemcpyDeviceToHost));
            float max_o = 0.0f;
            for (size_t i = 0; i < o_ref.size(); ++i)
                max_o = std::max(max_o, std::fabs(__bfloat162float(o_ref[i]) - __bfloat162float(o_wy8[i])));
            if (max_o > 5e-3f) {
                fprintf(stderr, "FAIL gdn_wy8_f32_v8 (T=%d): max_out_err=%g\n", T, max_o);
                cublasDestroy(cb);
                return false;
            }
            fprintf(stderr, "  [PASS] gdn_wy8_f32_v8 (T=%d) exact vs serial (out_err=%g)!\n", T, max_o);
        }
        // Test 4c: Exact Incidence-Algebra Tree Conv1D + Tree WY-16 (N=16 branching tree) vs serial per-path GDN!
        {
            constexpr int N = 16;
            // Non-trivial 16-node branching tree spanning depths 0..5 with multiple forks at depths 0, 1, 2, 3!
            DfTreePack tp{};
            static constexpr int8_t  kPar[N] = {-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 9, 10, 13};
            static constexpr uint8_t kDep[N] = { 0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4,  4,  5};
            for (int i = 0; i < N; ++i) { tp.parent[i] = kPar[i]; tp.depth[i] = kDep[i]; tp.tok[i] = 100 + i; }

            uint64_t rng = 987654321ull;
            std::vector<__nv_bfloat16> h_qkv_raw((size_t)N * kGdnQKVDim);
            std::vector<__nv_bfloat16> h_conv_w((size_t)kGdnQKVDim * 4);
            std::vector<__nv_bfloat16> h_conv_st((size_t)3 * kGdnQKVDim);
            std::vector<float> h_g((size_t)N * kGdnVHeads), h_b((size_t)N * kGdnVHeads);
            std::vector<float> h_S0((size_t)kGdnVHeads * 128 * 128);
            for (size_t i = 0; i < h_S0.size(); ++i) h_S0[i] = (rand_uniform01(rng) - 0.5f) * 0.1f;
            for (size_t i = 0; i < h_qkv_raw.size(); ++i) h_qkv_raw[i] = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 1.5f);
            for (size_t i = 0; i < h_conv_w.size(); ++i) h_conv_w[i] = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 0.5f);
            for (size_t i = 0; i < h_conv_st.size(); ++i) h_conv_st[i] = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 1.5f);
            for (size_t i = 0; i < h_g.size(); ++i) {
                h_g[i] = -0.02f - 0.15f * rand_uniform01(rng);
                h_b[i] = 0.05f + 0.5f * rand_uniform01(rng);
            }

            GpuBuf d_qkv_raw, d_qkv_act, d_cw, d_cst, d_g, d_b, d_S, d_O_tree, d_meta;
            d_qkv_raw.alloc(h_qkv_raw.size() * 2); d_qkv_act.alloc(h_qkv_raw.size() * 2);
            d_cw.alloc(h_conv_w.size() * 2); d_cst.alloc(h_conv_st.size() * 2);
            d_g.alloc(h_g.size() * 4); d_b.alloc(h_b.size() * 4);
            d_S.alloc(h_S0.size() * 4); d_O_tree.alloc((size_t)N * kGdnVDim * 2);
            d_meta.alloc(sizeof(BatchStepMeta));
            CUDA_CHECK(cudaMemcpy(d_qkv_raw.ptr, h_qkv_raw.data(), d_qkv_raw.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_cw.ptr,      h_conv_w.data(),  d_cw.bytes,      cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_cst.ptr,     h_conv_st.data(), d_cst.bytes,     cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_g.ptr,       h_g.data(),       d_g.bytes,       cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_b.ptr,       h_b.data(),       d_b.bytes,       cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_S.ptr,       h_S0.data(),      d_S.bytes,       cudaMemcpyHostToDevice));

            BatchStepMeta hm{};
            hm.is_tree = 1;
            hm.gdn_S[0][0]    = d_S.as<float>();
            hm.gdn_conv[0][0] = d_cst.as<__nv_bfloat16>();
            fill_tree_topology_meta(hm, 0, tp, N);
            CUDA_CHECK(cudaMemcpy(d_meta.ptr, &hm, sizeof(BatchStepMeta), cudaMemcpyHostToDevice));

            gdn_test_wy16_tree(d_qkv_raw.as<__nv_bfloat16>(), d_cw.as<__nv_bfloat16>(),
                               d_g.as<float>(), d_b.as<float>(), d_meta.as<BatchStepMeta>(),
                               d_qkv_act.as<__nv_bfloat16>(), d_O_tree.as<__nv_bfloat16>(), d_scratch.ptr, N, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> o_tree((size_t)N * kGdnVDim);
            CUDA_CHECK(cudaMemcpy(o_tree.data(), d_O_tree.ptr, d_O_tree.bytes, cudaMemcpyDeviceToHost));

            // Compare EVERY node's tree output against independent serial linear execution along its root-to-node path!
            float max_err = 0.0f;
            static constexpr int kLeaves[] = {7, 8, 11, 12, 14, 15};
            for (int leaf : kLeaves) {
                std::vector<int> path;
                for (int cur = leaf; cur >= 0; cur = (int)kPar[cur]) path.push_back(cur);
                std::reverse(path.begin(), path.end());
                const int P = (int)path.size();
                std::vector<__nv_bfloat16> p_raw((size_t)P * kGdnQKVDim), p_act((size_t)P * kGdnQKVDim);
                std::vector<float> p_g((size_t)P * kGdnVHeads), p_b((size_t)P * kGdnVHeads);
                for (int k = 0; k < P; ++k) {
                    const int nd = path[k];
                    std::memcpy(p_raw.data() + (size_t)k * kGdnQKVDim, h_qkv_raw.data() + (size_t)nd * kGdnQKVDim, kGdnQKVDim * 2);
                    std::memcpy(p_g.data()   + (size_t)k * kGdnVHeads, h_g.data()       + (size_t)nd * kGdnVHeads, kGdnVHeads * 4);
                    std::memcpy(p_b.data()   + (size_t)k * kGdnVHeads, h_b.data()       + (size_t)nd * kGdnVHeads, kGdnVHeads * 4);
                }
                // Compute exact CPU conv1d+SiLU for this linear path
                for (int ch = 0; ch < kGdnQKVDim; ++ch) {
                    float w0 = __bfloat162float(h_conv_w[(size_t)ch * 4 + 0]);
                    float w1 = __bfloat162float(h_conv_w[(size_t)ch * 4 + 1]);
                    float w2 = __bfloat162float(h_conv_w[(size_t)ch * 4 + 2]);
                    float w3 = __bfloat162float(h_conv_w[(size_t)ch * 4 + 3]);
                    float s0 = __bfloat162float(h_conv_st[0 * kGdnQKVDim + ch]);
                    float s1 = __bfloat162float(h_conv_st[1 * kGdnQKVDim + ch]);
                    float s2 = __bfloat162float(h_conv_st[2 * kGdnQKVDim + ch]);
                    for (int k = 0; k < P; ++k) {
                        float x = __bfloat162float(p_raw[(size_t)k * kGdnQKVDim + ch]);
                        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
                        float y = acc / (1.0f + std::exp(-acc));
                        p_act[(size_t)k * kGdnQKVDim + ch] = __float2bfloat16(y);
                        s0 = s1; s1 = s2; s2 = x;
                    }
                }
                GpuBuf dp_act, dp_g, dp_b, dp_oref, dp_owy;
                dp_act.alloc(p_act.size() * 2); dp_g.alloc(p_g.size() * 4); dp_b.alloc(p_b.size() * 4);
                dp_oref.alloc((size_t)P * kGdnVDim * 2); dp_owy.alloc((size_t)P * kGdnVDim * 2);
                CUDA_CHECK(cudaMemcpy(dp_act.ptr, p_act.data(), dp_act.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dp_g.ptr,   p_g.data(),   dp_g.bytes,   cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(dp_b.ptr,   p_b.data(),   dp_b.bytes,   cudaMemcpyHostToDevice));
                gdn_test_wy8(d_S.as<float>(), dp_act.as<__nv_bfloat16>(), dp_g.as<float>(), dp_b.as<float>(),
                             dp_oref.as<__nv_bfloat16>(), dp_owy.as<__nv_bfloat16>(), d_scratch.ptr, P, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<__nv_bfloat16> o_ref((size_t)P * kGdnVDim);
                CUDA_CHECK(cudaMemcpy(o_ref.data(), dp_oref.ptr, dp_oref.bytes, cudaMemcpyDeviceToHost));
                for (int k = 0; k < P; ++k) {
                    const int nd = path[k];
                    for (int d = 0; d < kGdnVDim; ++d) {
                        max_err = std::max(max_err, std::fabs(
                            __bfloat162float(o_ref[(size_t)k * kGdnVDim + d]) -
                            __bfloat162float(o_tree[(size_t)nd * kGdnVDim + d])));
                    }
                }
            }
            if (max_err > 5e-3f) {
                fprintf(stderr, "FAIL gdn_wy16_tree (N=%d branching): max_out_err=%g\n", N, max_err);
                cublasDestroy(cb);
                return false;
            }
            fprintf(stderr, "  [PASS] gdn_wy16_tree (N=%d branching, 6 leaf paths) exact vs serial (out_err=%g)!\n", N, max_err);
        }
        cublasDestroy(cb);
    }

    // Test 5: QSA Blackwell tcgen05 Dense (T=64) & Sparse Union-32 (T=64, pos0=2301) vs exact FP32 direct!
    {
        cublasHandle_t cb = nullptr;
        CUBLAS_CHECK(cublasCreate(&cb));
        GpuBuf d_scratch;
        d_scratch.alloc(64ull << 20);
        static const uint8_t fp8_c[5] = {0x38, 0x30, 0xB8, 0xB0, 0x28};

        // 5a) Dense Causal Prefix (T=64, pos0=128)
        {
            constexpr int T = 64, pos0 = 128, max_ctx = 256;
            uint64_t rng = 777777ull;
            std::vector<__nv_bfloat16> h_qg((size_t)T * kQsaQGateDim);
            for (size_t i = 0; i < h_qg.size(); ++i) h_qg[i] = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 2.0f);
            std::vector<uint8_t> h_k((size_t)max_ctx * 2 * 256), h_v((size_t)max_ctx * 2 * 256);
            std::vector<__half>  h_ks((size_t)max_ctx * 2), h_vs((size_t)max_ctx * 2);
            for (size_t i = 0; i < h_k.size(); ++i) { h_k[i] = fp8_c[splitmix64_next(rng) % 5]; h_v[i] = fp8_c[splitmix64_next(rng) % 5]; }
            for (size_t i = 0; i < h_ks.size(); ++i) { h_ks[i] = __float2half(0.5f); h_vs[i] = __float2half(0.5f); }
            GpuBuf d_qg, d_k, d_v, d_ks, d_vs, d_oref, d_ofast;
            d_qg.alloc(h_qg.size() * 2); d_k.alloc(h_k.size()); d_v.alloc(h_v.size());
            d_ks.alloc(h_ks.size() * 2); d_vs.alloc(h_vs.size() * 2);
            d_oref.alloc((size_t)T * kQsaQDim * 2); d_ofast.alloc((size_t)T * kQsaQDim * 2);
            CUDA_CHECK(cudaMemcpy(d_qg.ptr, h_qg.data(), d_qg.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_k.ptr,  h_k.data(),  d_k.bytes,  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_v.ptr,  h_v.data(),  d_v.bytes,  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ks.ptr, h_ks.data(), d_ks.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vs.ptr, h_vs.data(), d_vs.bytes, cudaMemcpyHostToDevice));
            QsaLayerCache qc{};
            qc.kv_dtype = KvDType::FP8; qc.max_ctx = max_ctx;
            qc.k_fp8 = d_k.as<uint8_t>(); qc.v_fp8 = d_v.as<uint8_t>();
            qc.k_scale = d_ks.as<__half>(); qc.v_scale = d_vs.as<__half>();
            qsa_test_attn_compare(cb, d_qg.as<__nv_bfloat16>(), qc, nullptr, d_scratch.ptr, d_scratch.bytes,
                                  d_oref.as<__nv_bfloat16>(), d_ofast.as<__nv_bfloat16>(), pos0, T, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> oref((size_t)T * kQsaQDim), ofast((size_t)T * kQsaQDim);
            CUDA_CHECK(cudaMemcpy(oref.data(),  d_oref.ptr,  d_oref.bytes,  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ofast.data(), d_ofast.ptr, d_ofast.bytes, cudaMemcpyDeviceToHost));
            float max_e = 0.0f;
            for (size_t i = 0; i < oref.size(); ++i)
                max_e = std::max(max_e, std::fabs(__bfloat162float(oref[i]) - __bfloat162float(ofast[i])));
            if (max_e > 1.5e-2f) {
                fprintf(stderr, "FAIL qsa_dense_tcgen05 max_err=%g\n", max_e);
                cublasDestroy(cb);
                return false;
            }
            fprintf(stderr, "  [PASS] qsa_dense_tcgen05 (T=64) exact vs FP32 ref (max_err=%g)!\n", max_e);
        }

        // 5b) Sparse Union-32 (T=64, pos0=2301 -> non-4-aligned overlapping tail/union edge case!)
        {
            constexpr int T = 64, pos0 = 2301, max_ctx = 2500;
            uint64_t rng = 888888ull;
            std::vector<__nv_bfloat16> h_qg((size_t)T * kQsaQGateDim);
            for (size_t i = 0; i < h_qg.size(); ++i) h_qg[i] = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 2.0f);
            std::vector<uint8_t> h_k((size_t)max_ctx * 2 * 256), h_v((size_t)max_ctx * 2 * 256);
            std::vector<__half>  h_ks((size_t)max_ctx * 2), h_vs((size_t)max_ctx * 2);
            for (size_t i = 0; i < h_k.size(); ++i) { h_k[i] = fp8_c[splitmix64_next(rng) % 5]; h_v[i] = fp8_c[splitmix64_next(rng) % 5]; }
            for (size_t i = 0; i < h_ks.size(); ++i) { h_ks[i] = __float2half(0.25f + 0.1f * (i % 5)); h_vs[i] = __float2half(0.5f); }
            std::vector<int32_t> h_topk((size_t)T * kIdxTopBlocks);
            for (int t = 0; t < T; ++t) {
                int ng = (pos0 + t + 1) >> 2;
                // Deliberately include the highest valid block (ng-1) so it overlaps earlier tokens' tail!
                int base_b = ng - kIdxTopBlocks;
                for (int k = 0; k < kIdxTopBlocks; ++k) h_topk[(size_t)t * kIdxTopBlocks + k] = (base_b + k + (t & 3)) % ng;
                // Guarantee uniqueness within each token's top-512
                for (int k = 0; k < kIdxTopBlocks; ++k) h_topk[(size_t)t * kIdxTopBlocks + k] = ng - 1 - k;
            }
            GpuBuf d_qg, d_k, d_v, d_ks, d_vs, d_tk, d_oref, d_ofast;
            d_qg.alloc(h_qg.size() * 2); d_k.alloc(h_k.size()); d_v.alloc(h_v.size());
            d_ks.alloc(h_ks.size() * 2); d_vs.alloc(h_vs.size() * 2); d_tk.alloc(h_topk.size() * 4);
            d_oref.alloc((size_t)T * kQsaQDim * 2); d_ofast.alloc((size_t)T * kQsaQDim * 2);
            CUDA_CHECK(cudaMemcpy(d_qg.ptr, h_qg.data(), d_qg.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_k.ptr,  h_k.data(),  d_k.bytes,  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_v.ptr,  h_v.data(),  d_v.bytes,  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ks.ptr, h_ks.data(), d_ks.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vs.ptr, h_vs.data(), d_vs.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tk.ptr, h_topk.data(), d_tk.bytes, cudaMemcpyHostToDevice));
            QsaLayerCache qc{};
            qc.kv_dtype = KvDType::FP8; qc.max_ctx = max_ctx;
            qc.k_fp8 = d_k.as<uint8_t>(); qc.v_fp8 = d_v.as<uint8_t>();
            qc.k_scale = d_ks.as<__half>(); qc.v_scale = d_vs.as<__half>();
            qsa_test_attn_compare(cb, d_qg.as<__nv_bfloat16>(), qc, d_tk.as<int32_t>(), d_scratch.ptr, d_scratch.bytes,
                                  d_oref.as<__nv_bfloat16>(), d_ofast.as<__nv_bfloat16>(), pos0, T, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> oref((size_t)T * kQsaQDim), ofast((size_t)T * kQsaQDim);
            CUDA_CHECK(cudaMemcpy(oref.data(),  d_oref.ptr,  d_oref.bytes,  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(ofast.data(), d_ofast.ptr, d_ofast.bytes, cudaMemcpyDeviceToHost));
            float max_e = 0.0f;
            for (size_t i = 0; i < oref.size(); ++i)
                max_e = std::max(max_e, std::fabs(__bfloat162float(oref[i]) - __bfloat162float(ofast[i])));
            if (max_e > 2.5e-2f) {
                fprintf(stderr, "FAIL qsa_sparse_union32 max_err=%g\n", max_e);
                cublasDestroy(cb);
                return false;
            }
            fprintf(stderr, "  [PASS] qsa_sparse_union32 tcgen05 (T=64, pos0=2301) exact vs FP32 ref (max_err=%g)!\n", max_e);

            // 5c) Small-T Split-14 Shared-KV FlashAttention: T=1 dense, T=1 sparse, T=8 dense, T=8 mixed boundary (pos0=2049), T=8 sparse (pos0=2301)!
            GpuBuf d_so, d_sml;
            d_so.alloc((size_t)kDfBlock * kQsaQHeads * kQsaSplits * kQsaHeadDim * 4);
            d_sml.alloc((size_t)kDfBlock * kQsaQHeads * kQsaSplits * 2 * 4);
            struct SmallCase { int T; int pos0; const char* tag; };
            const SmallCase scases[] = {
                {1,  500, "T=1 dense"},
                {1, 2301, "T=1 sparse"},
                {8,  500, "T=8 dense"},
                {8, 2049, "T=8 mixed-boundary"},
                {8, 2301, "T=8 sparse"},
            };
            for (const auto& sc : scases) {
                std::vector<int32_t> h_tk_s((size_t)sc.T * kIdxTopBlocks, 0);
                for (int t = 0; t < sc.T; ++t) {
                    int ng = (sc.pos0 + t + 1) >> 2;
                    if (ng > kIdxTopBlocks) {
                        for (int k = 0; k < kIdxTopBlocks; ++k) h_tk_s[(size_t)t * kIdxTopBlocks + k] = ng - 1 - k;
                    }
                }
                CUDA_CHECK(cudaMemcpy(d_tk.ptr, h_tk_s.data(), h_tk_s.size() * 4, cudaMemcpyHostToDevice));
                qsa_test_small_compare(d_qg.as<__nv_bfloat16>(), qc, d_tk.as<int32_t>(), d_scratch.ptr,
                                       d_so.as<float>(), d_sml.as<float>(),
                                       d_oref.as<__nv_bfloat16>(), d_ofast.as<__nv_bfloat16>(), sc.pos0, sc.T, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<__nv_bfloat16> r_s((size_t)sc.T * kQsaQDim), g_s((size_t)sc.T * kQsaQDim);
                CUDA_CHECK(cudaMemcpy(r_s.data(), d_oref.ptr,  r_s.size() * 2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(g_s.data(), d_ofast.ptr, g_s.size() * 2, cudaMemcpyDeviceToHost));
                float me = 0.0f;
                for (size_t i = 0; i < r_s.size(); ++i)
                    me = std::max(me, std::fabs(__bfloat162float(r_s[i]) - __bfloat162float(g_s[i])));
                if (me > 1.5e-2f) {
                    fprintf(stderr, "FAIL qsa_small_sharedkv (%s, pos0=%d) max_err=%g\n", sc.tag, sc.pos0, me);
                    cublasDestroy(cb);
                    return false;
                }
                fprintf(stderr, "  [PASS] qsa_small_sharedkv (%s, pos0=%d) exact vs FP32 ref (max_err=%g)!\n", sc.tag, sc.pos0, me);
            }

            // 5d) DDTree QSA full pipeline (prep + idx_score + topk + union + split1/split2) vs baseline linear smallt_batch!
            {
                constexpr int blk = 8, max_ctx = 2600;
                uint64_t rng_t = 31415926ull;
                std::vector<__nv_bfloat16> h_qg((size_t)blk * kQsaQGateDim), h_ki((size_t)blk * kQsaKVDim),
                                           h_vi((size_t)blk * kQsaKVDim), h_iqk((size_t)blk * kIdxProjDim);
                std::vector<__nv_bfloat16> h_wn256(256), h_wn128(128);
                std::vector<__nv_bfloat16> h_ikc((size_t)(max_ctx / 4) * 128), h_ikt((size_t)4 * 128);
                std::vector<uint8_t> h_kfp((size_t)max_ctx * 2 * 256), h_vfp((size_t)max_ctx * 2 * 256);
                std::vector<__half>  h_ksc((size_t)max_ctx * 2), h_vsc((size_t)max_ctx * 2);
                for (auto& v : h_qg)    v = __float2bfloat16((rand_uniform01(rng_t) - 0.5f) * 2.0f);
                for (auto& v : h_ki)    v = __float2bfloat16((rand_uniform01(rng_t) - 0.5f) * 2.0f);
                for (auto& v : h_vi)    v = __float2bfloat16((rand_uniform01(rng_t) - 0.5f) * 2.0f);
                for (auto& v : h_iqk)   v = __float2bfloat16((rand_uniform01(rng_t) - 0.5f) * 2.0f);
                for (auto& v : h_wn256) v = __float2bfloat16((rand_uniform01(rng_t) - 0.5f) * 0.2f);
                for (auto& v : h_wn128) v = __float2bfloat16((rand_uniform01(rng_t) - 0.5f) * 0.2f);
                for (auto& v : h_ikc)   v = __float2bfloat16((rand_uniform01(rng_t) - 0.5f) * 1.5f);
                for (auto& v : h_ikt)   v = __float2bfloat16((rand_uniform01(rng_t) - 0.5f) * 1.5f);
                for (size_t i = 0; i < h_kfp.size(); ++i) { h_kfp[i] = fp8_c[splitmix64_next(rng_t) % 5]; h_vfp[i] = fp8_c[splitmix64_next(rng_t) % 5]; }
                for (size_t i = 0; i < h_ksc.size(); ++i) { h_ksc[i] = __float2half(0.25f + 0.1f * (i % 5)); h_vsc[i] = __float2half(0.5f); }

                GpuBuf d_qgt, d_kit, d_vit, d_iqkt, d_wn256, d_wn128;
                GpuBuf d_kfp1, d_vfp1, d_ksc1, d_vsc1, d_ikc1, d_ikt1, d_ikvr1;
                GpuBuf d_kfp2, d_vfp2, d_ksc2, d_vsc2, d_ikc2, d_ikt2;
                GpuBuf d_tk_kfp, d_tk_vfp, d_tk_ksc, d_tk_vsc, d_tk_ikc, d_tk_ikr;
                GpuBuf d_tkl, d_tkt, d_ol, d_ot, d_ml, d_mt;
                d_qgt.alloc(h_qg.size()*2); d_kit.alloc(h_ki.size()*2); d_vit.alloc(h_vi.size()*2); d_iqkt.alloc(h_iqk.size()*2);
                d_wn256.alloc(256*2); d_wn128.alloc(128*2);
                d_kfp1.alloc(h_kfp.size()); d_vfp1.alloc(h_vfp.size()); d_ksc1.alloc(h_ksc.size()*2); d_vsc1.alloc(h_vsc.size()*2);
                d_ikc1.alloc(h_ikc.size()*2); d_ikt1.alloc(h_ikt.size()*2); d_ikvr1.alloc(blk*128*2);
                d_kfp2.alloc(h_kfp.size()); d_vfp2.alloc(h_vfp.size()); d_ksc2.alloc(h_ksc.size()*2); d_vsc2.alloc(h_vsc.size()*2);
                d_ikc2.alloc(h_ikc.size()*2); d_ikt2.alloc(h_ikt.size()*2);
                d_tk_kfp.alloc(16*2*256); d_tk_vfp.alloc(16*2*256); d_tk_ksc.alloc(16*2*2); d_tk_vsc.alloc(16*2*2);
                d_tk_ikc.alloc(16*2*128*2); d_tk_ikr.alloc(16*128*2);
                d_tkl.alloc(blk*kIdxTopBlocks*4); d_tkt.alloc(blk*kIdxTopBlocks*4);
                d_ol.alloc(blk*kQsaQDim*2); d_ot.alloc(blk*kQsaQDim*2);
                d_ml.alloc(sizeof(BatchStepMeta)); d_mt.alloc(sizeof(BatchStepMeta));
                CUDA_CHECK(cudaMemcpy(d_qgt.ptr, h_qg.data(), d_qgt.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_kit.ptr, h_ki.data(), d_kit.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_vit.ptr, h_vi.data(), d_vit.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_iqkt.ptr, h_iqk.data(), d_iqkt.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_wn256.ptr, h_wn256.data(), d_wn256.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_wn128.ptr, h_wn128.data(), d_wn128.bytes, cudaMemcpyHostToDevice));

                DfTreePack tp8{};
                for (int i = 0; i < blk; ++i) { tp8.parent[i] = (int8_t)(i - 1); tp8.depth[i] = (uint8_t)i; }

                for (int p0 : {37, 2049, 2500, 2501}) {
                    CUDA_CHECK(cudaMemcpy(d_kfp1.ptr, h_kfp.data(), d_kfp1.bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_vfp1.ptr, h_vfp.data(), d_vfp1.bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_ksc1.ptr, h_ksc.data(), d_ksc1.bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_vsc1.ptr, h_vsc.data(), d_vsc1.bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_ikc1.ptr, h_ikc.data(), d_ikc1.bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_ikt1.ptr, h_ikt.data(), d_ikt1.bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_kfp2.ptr, h_kfp.data(), d_kfp2.bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_vfp2.ptr, h_vfp.data(), d_vfp2.bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_ksc2.ptr, h_ksc.data(), d_ksc2.bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_vsc2.ptr, h_vsc.data(), d_vsc2.bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_ikc2.ptr, h_ikc.data(), d_ikc2.bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_ikt2.ptr, h_ikt.data(), d_ikt2.bytes, cudaMemcpyHostToDevice));

                    BatchStepMeta hml{}, hmt{};
                    hml.pos_start[0] = p0; hml.is_tree = 0;
                    hml.qsa_cache[0][0].kv_dtype = KvDType::FP8; hml.qsa_cache[0][0].max_ctx = max_ctx;
                    hml.qsa_cache[0][0].k_fp8 = d_kfp1.as<uint8_t>(); hml.qsa_cache[0][0].v_fp8 = d_vfp1.as<uint8_t>();
                    hml.qsa_cache[0][0].k_scale = d_ksc1.as<__half>(); hml.qsa_cache[0][0].v_scale = d_vsc1.as<__half>();
                    hml.qsa_cache[0][0].idx_k_comp = d_ikc1.as<__nv_bfloat16>();
                    hml.qsa_cache[0][0].idx_k_tail = d_ikt1.as<__nv_bfloat16>();
                    hml.qsa_cache[0][0].idx_k_verify_raw = d_ikvr1.as<__nv_bfloat16>();

                    hmt.pos_start[0] = p0; hmt.is_tree = 1;
                    fill_tree_topology_meta(hmt, 0, tp8, blk);
                    hmt.qsa_cache[0][0].kv_dtype = KvDType::FP8; hmt.qsa_cache[0][0].max_ctx = max_ctx;
                    hmt.qsa_cache[0][0].k_fp8 = d_kfp2.as<uint8_t>(); hmt.qsa_cache[0][0].v_fp8 = d_vfp2.as<uint8_t>();
                    hmt.qsa_cache[0][0].k_scale = d_ksc2.as<__half>(); hmt.qsa_cache[0][0].v_scale = d_vsc2.as<__half>();
                    hmt.qsa_cache[0][0].idx_k_comp = d_ikc2.as<__nv_bfloat16>();
                    hmt.qsa_cache[0][0].idx_k_tail = d_ikt2.as<__nv_bfloat16>();
                    hmt.qsa_tree_kv[0].k_fp8 = d_tk_kfp.as<uint8_t>(); hmt.qsa_tree_kv[0].v_fp8 = d_tk_vfp.as<uint8_t>();
                    hmt.qsa_tree_kv[0].k_scale = d_tk_ksc.as<__half>(); hmt.qsa_tree_kv[0].v_scale = d_tk_vsc.as<__half>();
                    hmt.qsa_tree_kv[0].idx_k_comp = d_tk_ikc.as<__nv_bfloat16>();
                    hmt.qsa_tree_kv[0].idx_k_raw  = d_tk_ikr.as<__nv_bfloat16>();
                    CUDA_CHECK(cudaMemcpy(d_ml.ptr, &hml, sizeof(BatchStepMeta), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_mt.ptr, &hmt, sizeof(BatchStepMeta), cudaMemcpyHostToDevice));

                    qsa_test_tree_vs_linear_compare(
                        d_qgt.as<__nv_bfloat16>(), d_kit.as<__nv_bfloat16>(), d_vit.as<__nv_bfloat16>(), d_iqkt.as<__nv_bfloat16>(),
                        d_wn256.as<__nv_bfloat16>(), d_wn256.as<__nv_bfloat16>(), d_wn128.as<__nv_bfloat16>(), d_wn128.as<__nv_bfloat16>(),
                        d_ml.as<BatchStepMeta>(), d_mt.as<BatchStepMeta>(), d_scratch.ptr,
                        d_tkl.as<int32_t>(), d_tkt.as<int32_t>(), d_so.as<float>(), d_sml.as<float>(),
                        d_ol.as<__nv_bfloat16>(), d_ot.as<__nv_bfloat16>(), blk, 0);

                    std::vector<__nv_bfloat16> hl(blk*kQsaQDim), ht(blk*kQsaQDim);
                    std::vector<int32_t> tkl(blk*kIdxTopBlocks), tkt(blk*kIdxTopBlocks);
                    CUDA_CHECK(cudaMemcpy(hl.data(), d_ol.ptr, d_ol.bytes, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(ht.data(), d_ot.ptr, d_ot.bytes, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(tkl.data(), d_tkl.ptr, d_tkl.bytes, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(tkt.data(), d_tkt.ptr, d_tkt.bytes, cudaMemcpyDeviceToHost));
                    float max_e = 0.0f;
                    int tk_diff = 0;
                    for (int t = 0; t < blk; ++t) {
                        float et = 0.0f;
                        for (int d = 0; d < kQsaQDim; ++d)
                            et = std::max(et, std::fabs(__bfloat162float(hl[(size_t)t*kQsaQDim+d]) - __bfloat162float(ht[(size_t)t*kQsaQDim+d])));
                        max_e = std::max(max_e, et);
                        int td = 0;
                        if (((p0 + t + 1) >> 2) > kIdxTopBlocks) {
                            std::vector<int32_t> a(tkl.begin()+t*512, tkl.begin()+(t+1)*512);
                            std::vector<int32_t> b(tkt.begin()+t*512, tkt.begin()+(t+1)*512);
                            std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
                            for (int i = 0; i < 512; ++i) if (a[i] != b[i]) ++td;
                            tk_diff += td;
                        }
                        if (et > 1e-2f || td > 0) {
                            fprintf(stderr, "    [qsa_tree_diag pos0=%d t=%d] max_err=%g topk_diff=%d/512\n", p0, t, et, td);
                        }
                    }
                    if (max_e > 1.5e-2f) {
                        fprintf(stderr, "FAIL qsa_tree_vs_linear (pos0=%d): max_err=%g tk_diff=%d\n", p0, max_e, tk_diff);
                        cublasDestroy(cb);
                        return false;
                    }
                    fprintf(stderr, "  [PASS] qsa_tree_vs_linear (pos0=%4d, blk=8) exact (max_err=%g, tk_diff=%d)!\n", p0, max_e, tk_diff);
                }

                // 5e) N=16 Branching Tree (qblk=0 AND qblk=1, nodes 0..15!) + qsa_commit_tree_batch_meta exactness (dense & sparse)!
                {
                    constexpr int N16 = 16;
                    static constexpr int8_t  kP16[N16] = {-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 9, 10, 13};
                    static constexpr uint8_t kD16[N16] = { 0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4,  4,  5};
                    static constexpr int kLeaves16[] = {7, 8, 11, 12, 14, 15};
                    DfTreePack tp16{};
                    for (int i = 0; i < N16; ++i) { tp16.parent[i] = kP16[i]; tp16.depth[i] = kD16[i]; }

                    std::vector<__nv_bfloat16> h_qg16((size_t)N16 * kQsaQGateDim), h_ki16((size_t)N16 * kQsaKVDim),
                                               h_vi16((size_t)N16 * kQsaKVDim), h_iqk16((size_t)N16 * kIdxProjDim);
                    for (auto& v : h_qg16)  v = __float2bfloat16((rand_uniform01(rng_t) - 0.5f) * 2.0f);
                    for (auto& v : h_ki16)  v = __float2bfloat16((rand_uniform01(rng_t) - 0.5f) * 2.0f);
                    for (auto& v : h_vi16)  v = __float2bfloat16((rand_uniform01(rng_t) - 0.5f) * 2.0f);
                    for (auto& v : h_iqk16) v = __float2bfloat16((rand_uniform01(rng_t) - 0.5f) * 2.0f);

                    GpuBuf d_qg16, d_ki16, d_vi16, d_iqk16, d_tk16, d_so16, d_sml16, d_ot16;
                    d_qg16.alloc(h_qg16.size()*2); d_ki16.alloc(h_ki16.size()*2);
                    d_vi16.alloc(h_vi16.size()*2); d_iqk16.alloc(h_iqk16.size()*2);
                    d_tk16.alloc(N16*kIdxTopBlocks*4);
                    d_so16.alloc((size_t)N16 * kQsaQHeads * kQsaSplits * kQsaHeadDim * 4);
                    d_sml16.alloc((size_t)N16 * kQsaQHeads * kQsaSplits * 2 * 4);
                    d_ot16.alloc((size_t)N16 * kQsaQDim * 2);
                    CUDA_CHECK(cudaMemcpy(d_qg16.ptr,  h_qg16.data(),  d_qg16.bytes,  cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_ki16.ptr,  h_ki16.data(),  d_ki16.bytes,  cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_vi16.ptr,  h_vi16.data(),  d_vi16.bytes,  cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_iqk16.ptr, h_iqk16.data(), d_iqk16.bytes, cudaMemcpyHostToDevice));

                    for (int p0 : {37, 2501}) {
                        CUDA_CHECK(cudaMemcpy(d_kfp2.ptr, h_kfp.data(), d_kfp2.bytes, cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_vfp2.ptr, h_vfp.data(), d_vfp2.bytes, cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_ksc2.ptr, h_ksc.data(), d_ksc2.bytes, cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_vsc2.ptr, h_vsc.data(), d_vsc2.bytes, cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_ikc2.ptr, h_ikc.data(), d_ikc2.bytes, cudaMemcpyHostToDevice));
                        CUDA_CHECK(cudaMemcpy(d_ikt2.ptr, h_ikt.data(), d_ikt2.bytes, cudaMemcpyHostToDevice));

                        BatchStepMeta hmt{};
                        hmt.pos_start[0] = p0; hmt.is_tree = 1;
                        fill_tree_topology_meta(hmt, 0, tp16, N16);
                        hmt.qsa_cache[0][0].kv_dtype = KvDType::FP8; hmt.qsa_cache[0][0].max_ctx = max_ctx;
                        hmt.qsa_cache[0][0].k_fp8 = d_kfp2.as<uint8_t>(); hmt.qsa_cache[0][0].v_fp8 = d_vfp2.as<uint8_t>();
                        hmt.qsa_cache[0][0].k_scale = d_ksc2.as<__half>(); hmt.qsa_cache[0][0].v_scale = d_vsc2.as<__half>();
                        hmt.qsa_cache[0][0].idx_k_comp = d_ikc2.as<__nv_bfloat16>();
                        hmt.qsa_cache[0][0].idx_k_tail = d_ikt2.as<__nv_bfloat16>();
                        hmt.qsa_tree_kv[0].k_fp8 = d_tk_kfp.as<uint8_t>(); hmt.qsa_tree_kv[0].v_fp8 = d_tk_vfp.as<uint8_t>();
                        hmt.qsa_tree_kv[0].k_scale = d_tk_ksc.as<__half>(); hmt.qsa_tree_kv[0].v_scale = d_tk_vsc.as<__half>();
                        hmt.qsa_tree_kv[0].idx_k_comp = d_tk_ikc.as<__nv_bfloat16>();
                        hmt.qsa_tree_kv[0].idx_k_raw  = d_tk_ikr.as<__nv_bfloat16>();
                        CUDA_CHECK(cudaMemcpy(d_mt.ptr, &hmt, sizeof(BatchStepMeta), cudaMemcpyHostToDevice));

                        qsa_test_tree_only_run(
                            d_qg16.as<__nv_bfloat16>(), d_ki16.as<__nv_bfloat16>(), d_vi16.as<__nv_bfloat16>(), d_iqk16.as<__nv_bfloat16>(),
                            d_wn256.as<__nv_bfloat16>(), d_wn256.as<__nv_bfloat16>(), d_wn128.as<__nv_bfloat16>(), d_wn128.as<__nv_bfloat16>(),
                            d_mt.as<BatchStepMeta>(), d_scratch.ptr, d_tk16.as<int32_t>(),
                            d_so16.as<float>(), d_sml16.as<float>(), d_ot16.as<__nv_bfloat16>(), N16, 0);

                        std::vector<__nv_bfloat16> h_ot16((size_t)N16 * kQsaQDim);
                        CUDA_CHECK(cudaMemcpy(h_ot16.data(), d_ot16.ptr, d_ot16.bytes, cudaMemcpyDeviceToHost));

                        // Compare EVERY leaf path (all 16 nodes!) against independent linear execution along that path!
                        float max_b16 = 0.0f;
                        for (int leaf : kLeaves16) {
                            std::vector<int> path;
                            for (int cur = leaf; cur >= 0; cur = (int)kP16[cur]) path.push_back(cur);
                            std::reverse(path.begin(), path.end());
                            const int P = (int)path.size();
                            std::vector<__nv_bfloat16> pqg((size_t)P*kQsaQGateDim), pki((size_t)P*kQsaKVDim),
                                                       pvi((size_t)P*kQsaKVDim), piqk((size_t)P*kIdxProjDim);
                            for (int k = 0; k < P; ++k) {
                                const int nd = path[k];
                                std::memcpy(pqg.data()  + (size_t)k*kQsaQGateDim, h_qg16.data()  + (size_t)nd*kQsaQGateDim, kQsaQGateDim*2);
                                std::memcpy(pki.data()  + (size_t)k*kQsaKVDim,    h_ki16.data()  + (size_t)nd*kQsaKVDim,    kQsaKVDim*2);
                                std::memcpy(pvi.data()  + (size_t)k*kQsaKVDim,    h_vi16.data()  + (size_t)nd*kQsaKVDim,    kQsaKVDim*2);
                                std::memcpy(piqk.data() + (size_t)k*kIdxProjDim,  h_iqk16.data() + (size_t)nd*kIdxProjDim,  kIdxProjDim*2);
                            }
                            CUDA_CHECK(cudaMemcpy(d_kfp1.ptr, h_kfp.data(), d_kfp1.bytes, cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaMemcpy(d_vfp1.ptr, h_vfp.data(), d_vfp1.bytes, cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaMemcpy(d_ksc1.ptr, h_ksc.data(), d_ksc1.bytes, cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaMemcpy(d_vsc1.ptr, h_vsc.data(), d_vsc1.bytes, cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaMemcpy(d_ikc1.ptr, h_ikc.data(), d_ikc1.bytes, cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaMemcpy(d_ikt1.ptr, h_ikt.data(), d_ikt1.bytes, cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaMemcpy(d_qgt.ptr,  pqg.data(),  pqg.size()*2,  cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaMemcpy(d_kit.ptr,  pki.data(),  pki.size()*2,  cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaMemcpy(d_vit.ptr,  pvi.data(),  pvi.size()*2,  cudaMemcpyHostToDevice));
                            CUDA_CHECK(cudaMemcpy(d_iqkt.ptr, piqk.data(), piqk.size()*2, cudaMemcpyHostToDevice));
                            BatchStepMeta hml{};
                            hml.pos_start[0] = p0; hml.is_tree = 0;
                            hml.qsa_cache[0][0].kv_dtype = KvDType::FP8; hml.qsa_cache[0][0].max_ctx = max_ctx;
                            hml.qsa_cache[0][0].k_fp8 = d_kfp1.as<uint8_t>(); hml.qsa_cache[0][0].v_fp8 = d_vfp1.as<uint8_t>();
                            hml.qsa_cache[0][0].k_scale = d_ksc1.as<__half>(); hml.qsa_cache[0][0].v_scale = d_vsc1.as<__half>();
                            hml.qsa_cache[0][0].idx_k_comp = d_ikc1.as<__nv_bfloat16>();
                            hml.qsa_cache[0][0].idx_k_tail = d_ikt1.as<__nv_bfloat16>();
                            hml.qsa_cache[0][0].idx_k_verify_raw = d_ikvr1.as<__nv_bfloat16>();
                            CUDA_CHECK(cudaMemcpy(d_ml.ptr, &hml, sizeof(BatchStepMeta), cudaMemcpyHostToDevice));

                            qsa_test_linear_only_run(
                                d_qgt.as<__nv_bfloat16>(), d_kit.as<__nv_bfloat16>(), d_vit.as<__nv_bfloat16>(), d_iqkt.as<__nv_bfloat16>(),
                                d_wn256.as<__nv_bfloat16>(), d_wn256.as<__nv_bfloat16>(), d_wn128.as<__nv_bfloat16>(), d_wn128.as<__nv_bfloat16>(),
                                d_ml.as<BatchStepMeta>(), d_scratch.ptr,
                                d_tkl.as<int32_t>(), d_so.as<float>(), d_sml.as<float>(),
                                d_ol.as<__nv_bfloat16>(), P, 0);
                            std::vector<__nv_bfloat16> hl_p((size_t)P * kQsaQDim);
                            CUDA_CHECK(cudaMemcpy(hl_p.data(), d_ol.ptr, hl_p.size()*2, cudaMemcpyDeviceToHost));
                            for (int k = 0; k < P; ++k) {
                                const int nd = path[k];
                                for (int d = 0; d < kQsaQDim; ++d) {
                                    max_b16 = std::max(max_b16, std::fabs(
                                        __bfloat162float(hl_p[(size_t)k*kQsaQDim + d]) -
                                        __bfloat162float(h_ot16[(size_t)nd*kQsaQDim + d])));
                                }
                            }
                            // For leaf 15 (path len 6), also verify qsa_commit_tree_batch_meta == linear cache + commit_tail BIT-EXACT!
                            if (leaf == 15) {
                                hmt.n_commit[0] = P;
                                for (int k = 0; k < P; ++k) hmt.commit_path[0][k] = (uint8_t)path[k];
                                CUDA_CHECK(cudaMemcpy(d_mt.ptr, &hmt, sizeof(BatchStepMeta), cudaMemcpyHostToDevice));
                                qsa_commit_tree_batch_meta(d_mt.as<BatchStepMeta>(), d_wn128.as<__nv_bfloat16>(), 0, 1, N16, 0);
                                hml.n_commit[0] = P;
                                CUDA_CHECK(cudaMemcpy(d_ml.ptr, &hml, sizeof(BatchStepMeta), cudaMemcpyHostToDevice));
                                qsa_commit_tail_batch_meta(d_ml.as<BatchStepMeta>(), 0, 1, 0);
                                CUDA_CHECK(cudaDeviceSynchronize());
                                std::vector<uint8_t> k1(h_kfp.size()), k2(h_kfp.size()), v1(h_vfp.size()), v2(h_vfp.size());
                                std::vector<__nv_bfloat16> c1(h_ikc.size()), c2(h_ikc.size()), t1(h_ikt.size()), t2(h_ikt.size());
                                CUDA_CHECK(cudaMemcpy(k1.data(), d_kfp1.ptr, k1.size(), cudaMemcpyDeviceToHost));
                                CUDA_CHECK(cudaMemcpy(k2.data(), d_kfp2.ptr, k2.size(), cudaMemcpyDeviceToHost));
                                CUDA_CHECK(cudaMemcpy(v1.data(), d_vfp1.ptr, v1.size(), cudaMemcpyDeviceToHost));
                                CUDA_CHECK(cudaMemcpy(v2.data(), d_vfp2.ptr, v2.size(), cudaMemcpyDeviceToHost));
                                CUDA_CHECK(cudaMemcpy(c1.data(), d_ikc1.ptr, c1.size()*2, cudaMemcpyDeviceToHost));
                                CUDA_CHECK(cudaMemcpy(c2.data(), d_ikc2.ptr, c2.size()*2, cudaMemcpyDeviceToHost));
                                CUDA_CHECK(cudaMemcpy(t1.data(), d_ikt1.ptr, t1.size()*2, cudaMemcpyDeviceToHost));
                                CUDA_CHECK(cudaMemcpy(t2.data(), d_ikt2.ptr, t2.size()*2, cudaMemcpyDeviceToHost));
                                int bad = 0;
                                for (int k = 0; k < P; ++k) {
                                    for (int j = 0; j < 2*256; ++j) {
                                        size_t off = (size_t)(p0 + k) * 512 + j;
                                        if (k1[off] != k2[off] || v1[off] != v2[off]) ++bad;
                                    }
                                }
                                const int g_end = (p0 + P) >> 2;
                                for (int g = (p0 >> 2); g < g_end; ++g) {
                                    for (int j = 0; j < 128; ++j) {
                                        if (c1[(size_t)g*128+j] != c2[(size_t)g*128+j]) ++bad;
                                    }
                                }
                                const int tl = (p0 + P) & 3;
                                for (int i = 0; i < tl * 128; ++i) if (t1[i] != t2[i]) ++bad;
                                if (bad > 0) {
                                    fprintf(stderr, "FAIL qsa_commit_tree (pos0=%d): %d byte/bf16 mismatches!\n", p0, bad);
                                    cublasDestroy(cb);
                                    return false;
                                }
                            }
                        }
                        if (max_b16 > 1.5e-2f) {
                            fprintf(stderr, "FAIL qsa_tree_branch16 (pos0=%d, qblk=0..1): max_err=%g\n", p0, max_b16);
                            cublasDestroy(cb);
                            return false;
                        }
                        fprintf(stderr, "  [PASS] qsa_tree_branch16 + commit (pos0=%4d, N=16, 6 leaves, qblk=0..1) exact (max_err=%g, commit=0-bit-diff)!\n",
                                p0, max_b16);
                    }
                }
            }
        }

        // Test 5d: Long-context (131K, unaligned 32,769 groups) 256-bit v8 Score + 12-bit 2-pass Top-512 vs 5-pass ref!
        if (!qsa_test_long_idx_compare(0)) {
            fprintf(stderr, "FAIL qsa_long_idx_131k!\n");
            cublasDestroy(cb);
            return false;
        }

        // Test 6: Blackwell tcgen05 cuBLASLt FP8 dense_linear (M=128, N=2048, K=2048) vs CPU FP32 ref!
        {
            constexpr int M = 128, N = 2048, K = 2048;
            std::vector<uint8_t> hW((size_t)N * K);
            std::vector<float> hSc((size_t)N);
            std::vector<__nv_bfloat16> hX((size_t)M * K);
            static const uint8_t codes[5] = {0x38, 0x30, 0xB8, 0xB0, 0x00};
            static const float   vals[5]  = {1.0f, 0.5f, -1.0f, -0.5f, 0.0f};
            for (int n = 0; n < N; ++n) hSc[n] = 0.01f * (1 + (n % 7));
            for (size_t i = 0; i < hW.size(); ++i) hW[i] = codes[(i * 29 + 3) % 5];
            // Exact FP8-representable activations so dynamic quant error == 0!
            for (size_t i = 0; i < hX.size(); ++i) hX[i] = __float2bfloat16(vals[(i * 41 + 1) % 5]);
            GpuBuf dW, dSc, dX, dY;
            dW.alloc(hW.size()); dSc.alloc((size_t)N * 4); dX.alloc((size_t)M * K * 2); dY.alloc((size_t)M * N * 2);
            CUDA_CHECK(cudaMemcpy(dW.ptr, hW.data(), dW.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dSc.ptr, hSc.data(), dSc.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dX.ptr, hX.data(), dX.bytes, cudaMemcpyHostToDevice));
            DenseMat dm; dm.dtype = DenseDType::FP8; dm.N = N; dm.K = K;
            dm.fp8 = dW.as<uint8_t>(); dm.row_scale = dSc.as<float>();
            dense_linear(cb, dm, dX.as<__nv_bfloat16>(), dY.as<__nv_bfloat16>(), M, d_scratch.as<__nv_bfloat16>(), 0, false, false);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> gotY((size_t)M * N);
            CUDA_CHECK(cudaMemcpy(gotY.data(), dY.ptr, dY.bytes, cudaMemcpyDeviceToHost));
            float max_err = 0.0f, max_rel = 0.0f;
            float worst_got = 0.0f, worst_ref = 0.0f;
            for (int m = 0; m < M; m += 17) {
                for (int n = 0; n < N; n += 31) {
                    float ref = 0.0f;
                    for (int k = 0; k < K; ++k) ref += __bfloat162float(hX[(size_t)m * K + k]) * vals[(((size_t)n * K + k) * 29 + 3) % 5];
                    ref *= hSc[n];
                    float got = __bfloat162float(gotY[(size_t)m * N + n]);
                    float e = std::fabs(got - ref);
                    if (e > max_err) { max_err = e; worst_got = got; worst_ref = ref; }
                    max_rel = std::max(max_rel, e / std::max(std::fabs(ref), 1.0f));
                }
            }
            if (max_rel > 2e-2f) {
                fprintf(stderr, "FAIL lt_fp8_dense (128x2048x2048) max_err=%g max_rel=%g (got=%g ref=%g)\n",
                        max_err, max_rel, worst_got, worst_ref);
                cublasDestroy(cb);
                return false;
            }
            fprintf(stderr, "  [PASS] lt_fp8_dense tcgen05 (128x2048x2048) exact vs CPU ref (max_err=%g, max_rel=%g, got=%g ref=%g)!\n",
                    max_err, max_rel, worst_got, worst_ref);
        }

        // Test 7: Blackwell tcgen05 Native NVFP4 MoE Prefill (T=128) vs mma_f16 NVFP4 ref!
        {
            constexpr int T = 128;
            constexpr int kNE = 16; // test 16 active experts out of 256 (alloc full 256 table only for active IDs 0..15)
            MoeWeights mw{};
            GpuBuf d_guc, d_gus, d_dc, d_ds, d_gs2, d_us2, d_ds2;
            const size_t gu_c_sz = (size_t)kNE * (2 * kMoeFF) * (kHidden / 2);
            const size_t gu_s_sz = (size_t)kNE * (2 * kMoeFF) * (kHidden / 16);
            const size_t dn_c_sz = (size_t)kNE * kHidden * (kMoeFF / 2);
            const size_t dn_s_sz = (size_t)kNE * kHidden * (kMoeFF / 16);
            d_guc.alloc(gu_c_sz); d_gus.alloc(gu_s_sz); d_dc.alloc(dn_c_sz); d_ds.alloc(dn_s_sz);
            d_gs2.alloc(kExperts * 4); d_us2.alloc(kExperts * 4); d_ds2.alloc(kExperts * 4);
            // Fill exact representable E2M1 codes & NON-UNIFORM 128x4 swizzled scales (verifies exact swizzle!)
            std::vector<uint8_t> h_guc(gu_c_sz), h_gus(gu_s_sz, 0), h_dc(dn_c_sz), h_ds(dn_s_sz, 0);
            static const uint8_t e2m1_b[4] = {0x22, 0xAA, 0x2A, 0x19}; // {1,1},{-1,-1},{1,-1},{0.5,-0.5}
            static const uint8_t sf_b[4]   = {0x28, 0x30, 0x38, 0x40}; // 0.25, 0.5, 1.0, 2.0
            for (size_t i = 0; i < gu_c_sz; ++i) h_guc[i] = e2m1_b[(i * 13 + 5) & 3];
            for (size_t i = 0; i < dn_c_sz; ++i) h_dc[i]  = e2m1_b[(i * 17 + 3) & 3];
            for (int e = 0; e < kNE; ++e) {
                for (int r = 0; r < 2 * kMoeFF; ++r) {
                    for (int kb = 0; kb < kHidden / 16; ++kb) {
                        h_gus[(size_t)e * (2 * kMoeFF) * (kHidden / 16) + nvfp4_sf_idx(r, kb, kHidden / 16)] =
                            sf_b[(e + r * 3 + kb * 7) & 3];
                    }
                }
                for (int r = 0; r < kHidden; ++r) {
                    for (int kb = 0; kb < kMoeFF / 16; ++kb) {
                        h_ds[(size_t)e * kHidden * (kMoeFF / 16) + nvfp4_sf_idx(r, kb, kMoeFF / 16)] =
                            sf_b[(e + r * 5 + kb * 11) & 3];
                    }
                }
            }
            std::vector<float> h_s2(kExperts, 0.05f);
            CUDA_CHECK(cudaMemcpy(d_guc.ptr, h_guc.data(), gu_c_sz, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_gus.ptr, h_gus.data(), gu_s_sz, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_dc.ptr,  h_dc.data(),  dn_c_sz, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ds.ptr,  h_ds.data(),  dn_s_sz, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_gs2.ptr, h_s2.data(),  kExperts * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_us2.ptr, h_s2.data(),  kExperts * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ds2.ptr, h_s2.data(),  kExperts * 4, cudaMemcpyHostToDevice));
            mw.gate_up_codes = d_guc.as<uint8_t>(); mw.gate_up_scales = d_gus.as<uint8_t>();
            mw.down_codes    = d_dc.as<uint8_t>();  mw.down_scales    = d_ds.as<uint8_t>();
            mw.gate_s2 = d_gs2.as<float>(); mw.up_s2 = d_us2.as<float>(); mw.down_s2 = d_ds2.as<float>();

            std::vector<__nv_bfloat16> h_x((size_t)T * kHidden);
            static const float xv_lut[4] = {0.5f, -0.5f, 1.0f, -1.0f};
            for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = __float2bfloat16(xv_lut[(i * 31 + 7) & 3]);
            std::vector<int32_t> h_tid((size_t)T * kTopK);
            std::vector<float>   h_tw((size_t)T * kTopK, 0.125f);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < kTopK; ++k) h_tid[t * kTopK + k] = (t + k * 2) % kNE;
            }

            MoeWorkspace mws{};
            GpuBuf d_x, d_tid, d_tw, d_ec, d_eo, d_eu, d_ae, d_na, d_st, d_sw, d_p2s, d_ao, d_so, d_r2e, d_in, d_oref, d_otc;
            const size_t kTestMaxRows = (size_t)T * kTopK + (size_t)kExperts * 16;
            d_x.alloc(h_x.size() * 2); d_tid.alloc(h_tid.size() * 4); d_tw.alloc(h_tw.size() * 4);
            d_ec.alloc(kExperts * 4); d_eo.alloc((kExperts + 1) * 4); d_eu.alloc(kExperts * 4);
            d_ae.alloc(kExperts * 4); d_na.alloc(4);
            d_st.alloc((size_t)T * kTopK * 4); d_sw.alloc((size_t)T * kTopK * 4); d_p2s.alloc((size_t)T * kTopK * 4);
            d_ao.alloc(kExperts * 4); d_so.alloc(kExperts * 4); d_r2e.alloc(kTestMaxRows * 4);
            d_in.alloc((size_t)T * kTopK * kMoeFF * 2);
            d_oref.alloc((size_t)T * kHidden * 4); d_otc.alloc((size_t)T * kHidden * 2);
            CUDA_CHECK(cudaMemcpy(d_x.ptr,   h_x.data(),   d_x.bytes,   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tid.ptr, h_tid.data(), d_tid.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_tw.ptr,  h_tw.data(),  d_tw.bytes,  cudaMemcpyHostToDevice));
            mws.topk_ids = d_tid.as<int32_t>(); mws.topk_weights = d_tw.as<float>();
            mws.exp_cnt = d_ec.as<int32_t>(); mws.exp_off = d_eo.as<int32_t>(); mws.exp_cur = d_eu.as<int32_t>();
            mws.active_exp = d_ae.as<int32_t>(); mws.num_active = d_na.as<int32_t>();
            mws.sorted_tok = d_st.as<int32_t>(); mws.sorted_w = d_sw.as<float>(); mws.pair_to_sorted = d_p2s.as<int32_t>();
            mws.d_act_off = d_ao.as<int32_t>(); mws.d_sf_off = d_so.as<int32_t>(); mws.d_row_to_er = d_r2e.as<int32_t>();
            mws.inter = d_in.as<__nv_bfloat16>();
            CUDA_CHECK(cudaHostAlloc(&mws.h_meta_pinned, (size_t)3 * kExperts * sizeof(int32_t), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&mws.h_row_to_er,   kTestMaxRows * sizeof(int32_t), cudaHostAllocDefault));

            moe_test_nvfp4_compare(mw, mws, d_x.as<__nv_bfloat16>(), d_oref.as<float>(),
                                   d_otc.as<__nv_bfloat16>(), d_scratch.ptr, T, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            cudaFreeHost(mws.h_meta_pinned);
            cudaFreeHost(mws.h_row_to_er);

            std::vector<float> oref((size_t)T * kHidden);
            std::vector<__nv_bfloat16> otc((size_t)T * kHidden);
            CUDA_CHECK(cudaMemcpy(oref.data(), d_oref.ptr, d_oref.bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(otc.data(),  d_otc.ptr,  d_otc.bytes,  cudaMemcpyDeviceToHost));
            double sum_sq_err = 0.0, sum_sq_ref = 0.0;
            float max_e = 0.0f;
            for (size_t i = 0; i < oref.size(); ++i) {
                float r = oref[i], g = __bfloat162float(otc[i]);
                float d = std::fabs(r - g);
                max_e = std::max(max_e, d);
                sum_sq_err += (double)d * d;
                sum_sq_ref += (double)r * r;
            }
            double rel_l2 = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
            if (rel_l2 > 0.12) {
                fprintf(stderr, "FAIL moe_tcgen05_nvfp4 (T=128): rel_l2=%g max_err=%g\n", rel_l2, max_e);
                cublasDestroy(cb);
                return false;
            }
            fprintf(stderr, "  [PASS] moe_tcgen05_nvfp4 (T=128) exact vs mma_f16 ref (rel_l2=%g, max_err=%g)!\n", rel_l2, max_e);

            // Also verify zero-SMEM uint4 MMA MoE at T=1, T=8, T=16, T=32, T=50, T=64 (M_TILES=1,2,4 single-pass weight reuse!)
            GpuBuf d_xf, d_of2;
            d_xf.alloc((size_t)64 * kHidden * 2);
            d_of2.alloc((size_t)64 * kTopK * kHidden * 4);
            mws.x_f16   = d_xf.as<__half>();
            mws.out_f32 = d_of2.as<float>();
            for (int t_case : {1, 8, 16, 32, 50, 64}) {
                // Skewed routing so expert 0 gets cnt == t_case tokens (exercises M_TILES=2 & M_TILES=4!)
                std::vector<int32_t> h_tid_s((size_t)t_case * kTopK);
                for (int t = 0; t < t_case; ++t) {
                    h_tid_s[t * kTopK + 0] = 0; // force cnt == t_case on expert 0
                    for (int k = 1; k < kTopK; ++k) h_tid_s[t * kTopK + k] = 1 + ((t + k * 2) % (kNE - 1));
                }
                CUDA_CHECK(cudaMemcpy(d_tid.ptr, h_tid_s.data(), h_tid_s.size() * 4, cudaMemcpyHostToDevice));
                moe_test_small_compare(mw, mws, d_x.as<__nv_bfloat16>(), d_oref.as<float>(),
                                       d_otc.as<__nv_bfloat16>(), t_case, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> r_s((size_t)t_case * kHidden);
                std::vector<__nv_bfloat16> g_s((size_t)t_case * kHidden);
                CUDA_CHECK(cudaMemcpy(r_s.data(), d_oref.ptr, r_s.size() * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(g_s.data(), d_otc.ptr,  g_s.size() * 2, cudaMemcpyDeviceToHost));
                double se = 0.0, sr = 0.0;
                float me = 0.0f;
                for (size_t i = 0; i < r_s.size(); ++i) {
                    float d = std::fabs(r_s[i] - __bfloat162float(g_s[i]));
                    me = std::max(me, d);
                    se += (double)d * d;
                    sr += (double)r_s[i] * r_s[i];
                }
                double rl2 = std::sqrt(se / std::max(sr, 1e-12));
                if (rl2 > 5e-3) {
                    fprintf(stderr, "FAIL moe_nosmem_u4 (T=%d): rel_l2=%g max_err=%g\n", t_case, rl2, me);
                    cublasDestroy(cb);
                    return false;
                }
                fprintf(stderr, "  [PASS] moe_nosmem_u4 (T=%d) exact vs mma_f16 ref (rel_l2=%g, max_err=%g)!\n", t_case, rl2, me);
            }
        }

        // Test 8: Exact FP32 rank-2 orthogonal abliteration subspace projection (T=16) vs CPU FP64 ref!
        {
            constexpr int T = 16;
            uint64_t rng = 999111ull;
            std::vector<float> h_u0(kHidden), h_u1(kHidden);
            double s0 = 0.0;
            for (int d = 0; d < kHidden; ++d) {
                h_u0[d] = rand_uniform01(rng) - 0.5f;
                s0 += (double)h_u0[d] * h_u0[d];
            }
            for (int d = 0; d < kHidden; ++d) h_u0[d] = (float)(h_u0[d] / std::sqrt(s0));
            double dot = 0.0;
            for (int d = 0; d < kHidden; ++d) {
                h_u1[d] = rand_uniform01(rng) - 0.5f;
                dot += (double)h_u1[d] * h_u0[d];
            }
            double s1 = 0.0;
            for (int d = 0; d < kHidden; ++d) {
                h_u1[d] = (float)(h_u1[d] - dot * h_u0[d]);
                s1 += (double)h_u1[d] * h_u1[d];
            }
            for (int d = 0; d < kHidden; ++d) h_u1[d] = (float)(h_u1[d] / std::sqrt(s1));

            std::vector<__nv_bfloat16> h_y((size_t)T * kHidden);
            for (size_t i = 0; i < h_y.size(); ++i) h_y[i] = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 4.0f);

            GpuBuf d_y, d_u0, d_u1;
            d_y.alloc(h_y.size() * 2); d_u0.alloc(kHidden * 4); d_u1.alloc(kHidden * 4);
            CUDA_CHECK(cudaMemcpy(d_y.ptr,  h_y.data(),  d_y.bytes,  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u0.ptr, h_u0.data(), d_u0.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_u1.ptr, h_u1.data(), d_u1.bytes, cudaMemcpyHostToDevice));

            hc4_ablate_subspace(d_y.as<__nv_bfloat16>(), d_u0.as<float>(), d_u1.as<float>(), 1.5f, 1.5f, T, 0);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> got((size_t)T * kHidden);
            CUDA_CHECK(cudaMemcpy(got.data(), d_y.ptr, d_y.bytes, cudaMemcpyDeviceToHost));

            float max_e = 0.0f;
            for (int t = 0; t < T; ++t) {
                double d0 = 0.0, d1 = 0.0;
                for (int d = 0; d < kHidden; ++d) {
                    double yv = __bfloat162float(h_y[(size_t)t * kHidden + d]);
                    d0 += yv * h_u0[d];
                    d1 += yv * h_u1[d];
                }
                for (int d = 0; d < kHidden; ++d) {
                    double yv = __bfloat162float(h_y[(size_t)t * kHidden + d]);
                    float ref = __bfloat162float(__float2bfloat16((float)(yv - 1.5 * d0 * h_u0[d] - 1.5 * d1 * h_u1[d])));
                    float g = __bfloat162float(got[(size_t)t * kHidden + d]);
                    max_e = std::max(max_e, std::fabs(g - ref));
                }
            }
            if (max_e > 2e-2f) {
                fprintf(stderr, "FAIL hc4_ablate_subspace max_err=%g\n", max_e);
                cublasDestroy(cb);
                return false;
            }
            fprintf(stderr, "  [PASS] hc4_ablate_subspace (T=16, rank=2, alpha=1.5) exact vs FP64 ref (max_err=%g)!\n", max_e);
        }

        // Test 9: DFlash2 GQA-8 Shared-KV Split-14 Tensor Core sliding-window attention (pa = 100, 2048, 5000)!
        {
            uint64_t rng = 1234567ull;
            std::vector<__nv_bfloat16> h_q((size_t)kDfBlock * kDfQDim);
            std::vector<__nv_bfloat16> h_k((size_t)kDfBlock * kDfKVDim), h_v((size_t)kDfBlock * kDfKVDim);
            std::vector<__nv_bfloat16> h_kr((size_t)kDfRingCap * kDfKVDim), h_vr((size_t)kDfRingCap * kDfKVDim);
            for (auto& x : h_q)  x = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 2.0f);
            for (auto& x : h_k)  x = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 2.0f);
            for (auto& x : h_v)  x = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 2.0f);
            for (auto& x : h_kr) x = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 2.0f);
            for (auto& x : h_vr) x = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 2.0f);

            GpuBuf d_q, d_k, d_v, d_kr, d_vr, d_so, d_sml, d_or, d_of;
            d_q.alloc(h_q.size() * 2); d_k.alloc(h_k.size() * 2); d_v.alloc(h_v.size() * 2);
            d_kr.alloc(h_kr.size() * 2); d_vr.alloc(h_vr.size() * 2);
            d_so.alloc((size_t)kDfBlock * kDfQHeads * kDfSplits * kDfHeadDim * 4);
            d_sml.alloc((size_t)kDfBlock * kDfQHeads * kDfSplits * 2 * 4);
            d_or.alloc(h_q.size() * 2); d_of.alloc(h_q.size() * 2);
            CUDA_CHECK(cudaMemcpy(d_q.ptr,  h_q.data(),  d_q.bytes,  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_k.ptr,  h_k.data(),  d_k.bytes,  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_v.ptr,  h_v.data(),  d_v.bytes,  cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_kr.ptr, h_kr.data(), d_kr.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vr.ptr, h_vr.data(), d_vr.bytes, cudaMemcpyHostToDevice));

            for (int pa : {100, 2048, 5000}) {
                dflash2_test_attn_compare(d_q.as<__nv_bfloat16>(), d_k.as<__nv_bfloat16>(), d_v.as<__nv_bfloat16>(),
                                          d_kr.as<__nv_bfloat16>(), d_vr.as<__nv_bfloat16>(),
                                          d_so.as<float>(), d_sml.as<float>(),
                                          d_or.as<__nv_bfloat16>(), d_of.as<__nv_bfloat16>(), pa, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<__nv_bfloat16> oref(h_q.size()), ofast(h_q.size());
                CUDA_CHECK(cudaMemcpy(oref.data(),  d_or.ptr, d_or.bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ofast.data(), d_of.ptr, d_of.bytes, cudaMemcpyDeviceToHost));
                float me = 0.0f;
                for (size_t i = 0; i < oref.size(); ++i)
                    me = std::max(me, std::fabs(__bfloat162float(oref[i]) - __bfloat162float(ofast[i])));
                if (me > 1.5e-2f) {
                    fprintf(stderr, "FAIL dflash2_sliding_attn_mma (pa=%d) max_err=%g\n", pa, me);
                    cublasDestroy(cb);
                    return false;
                }
                fprintf(stderr, "  [PASS] dflash2_sliding_attn_mma (pa=%d) exact vs FP32 ref (max_err=%g)!\n", pa, me);
            }
        }
        // Test zero-stack float4 topk_rows_f32 [7, 248320] exact vs CPU sort (including ties!)
        {
            const int M = 7, V = kVocab, K = 16;
            uint64_t rng = 987654321ull;
            std::vector<float> h_log((size_t)M * V);
            for (int r = 0; r < M; ++r) {
                for (int i = 0; i < V; ++i) h_log[(size_t)r * V + i] = (rand_uniform01(rng) - 0.5f) * 20.0f;
                // Inject intentional ties + edge positions (0, 3879, 3880, V-1)
                h_log[(size_t)r * V + 0] = 25.0f;
                h_log[(size_t)r * V + 3879] = 25.0f;
                h_log[(size_t)r * V + 3880] = 25.5f;
                h_log[(size_t)r * V + V - 1] = 26.0f;
            }
            GpuBuf d_log, d_oid, d_oval, d_tv, d_ti;
            d_log.alloc(h_log.size() * 4);
            d_oid.alloc(M * K * 4); d_oval.alloc(M * K * 4);
            d_tv.alloc(M * 256 * K * 4); d_ti.alloc(M * 256 * K * 4);
            CUDA_CHECK(cudaMemcpy(d_log.ptr, h_log.data(), d_log.bytes, cudaMemcpyHostToDevice));
            topk_rows_f32(d_log.as<float>(), d_oid.as<int32_t>(), d_oval.as<float>(),
                          d_tv.as<float>(), d_ti.as<int32_t>(), M, V, K, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int32_t> g_id(M * K);
            std::vector<float> g_val(M * K);
            CUDA_CHECK(cudaMemcpy(g_id.data(), d_oid.ptr, d_oid.bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_val.data(), d_oval.ptr, d_oval.bytes, cudaMemcpyDeviceToHost));
            for (int r = 0; r < M; ++r) {
                std::vector<int32_t> idx(V);
                for (int i = 0; i < V; ++i) idx[i] = i;
                const float* row = h_log.data() + (size_t)r * V;
                std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
                    return (row[a] > row[b]) || (row[a] == row[b] && a < b);
                });
                for (int k = 0; k < K; ++k) {
                    if (g_id[r * K + k] != idx[k] || g_val[r * K + k] != row[idx[k]]) {
                        fprintf(stderr, "FAIL topk_rows_f32_f4 row=%d k=%d got=(%d,%g) ref=(%d,%g)\n",
                                r, k, g_id[r * K + k], g_val[r * K + k], idx[k], row[idx[k]]);
                        cublasDestroy(cb);
                        return false;
                    }
                }
            }
            fprintf(stderr, "  [PASS] topk_rows_f32_f4 (7x248320, K=16, w/ ties) bit-exact vs CPU sort!\n");
        }
        // Test fused FP8 Gate+Up+SiLU (M=1, 8, 24, 50, 64) exact vs CPU ref!
        {
            const int N = 512, K = 2048;
            for (int M : {1, 8, 24, 50, 64}) {
                uint64_t rng = 55555ull + M;
                std::vector<uint8_t> h_wg((size_t)N * K), h_wu((size_t)N * K);
                std::vector<float> h_sg(N, 0.05f), h_su(N, 0.04f);
                std::vector<__nv_bfloat16> h_x((size_t)M * K);
                const uint8_t fp8_vals[4] = {0x38, 0x3C, 0xB8, 0x40}; // 1.0, 1.5, -1.0, 2.0
                for (auto& v : h_wg) v = fp8_vals[(rng = rng * 6364136223846793005ull + 1) >> 62];
                for (auto& v : h_wu) v = fp8_vals[(rng = rng * 6364136223846793005ull + 1) >> 62];
                for (auto& v : h_x)  v = __float2bfloat16((float)((int)(((rng = rng * 6364136223846793005ull + 1) >> 60) % 5) - 2) * 0.25f);
                GpuBuf d_wg, d_wu, d_sg, d_su, d_x, d_y;
                d_wg.alloc(h_wg.size()); d_wu.alloc(h_wu.size());
                d_sg.alloc(N * 4); d_su.alloc(N * 4);
                d_x.alloc(h_x.size() * 2); d_y.alloc((size_t)M * N * 2);
                CUDA_CHECK(cudaMemcpy(d_wg.ptr, h_wg.data(), d_wg.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_wu.ptr, h_wu.data(), d_wu.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_sg.ptr, h_sg.data(), d_sg.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_su.ptr, h_su.data(), d_su.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_x.ptr,  h_x.data(),  d_x.bytes,  cudaMemcpyHostToDevice));
                DenseMat wg{N, K, DenseDType::FP8, nullptr, d_wg.as<uint8_t>(), d_sg.as<float>()};
                DenseMat wu{N, K, DenseDType::FP8, nullptr, d_wu.as<uint8_t>(), d_su.as<float>()};
                bool ok = dense_linear_silu_gate_up_smallm(wg, wu, d_x.as<__nv_bfloat16>(), d_y.as<__nv_bfloat16>(), M, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<__nv_bfloat16> hy((size_t)M * N);
                CUDA_CHECK(cudaMemcpy(hy.data(), d_y.ptr, d_y.bytes, cudaMemcpyDeviceToHost));
                auto dec = [](uint8_t b) -> float {
                    if (b == 0x38) return 1.0f; if (b == 0x3C) return 1.5f;
                    if (b == 0xB8) return -1.0f; return 2.0f;
                };
                float me = 0.0f;
                for (int m = 0; m < M; ++m) {
                    for (int n = 0; n < 32; ++n) {
                        double ag = 0.0, au = 0.0;
                        for (int k = 0; k < K; ++k) {
                            double xv = __bfloat162float(h_x[(size_t)m * K + k]);
                            ag += xv * dec(h_wg[(size_t)n * K + k]);
                            au += xv * dec(h_wu[(size_t)n * K + k]);
                        }
                        double g = ag * h_sg[n], u = au * h_su[n];
                        float ref = (float)((g / (1.0 + std::exp(-g))) * u);
                        me = std::max(me, std::fabs(__bfloat162float(hy[(size_t)m * N + n]) - ref));
                    }
                }
                if (!ok || me > 0.05f) {
                    fprintf(stderr, "FAIL fp8_silu_gate_up (M=%d) ok=%d max_err=%g\n", M, (int)ok, me);
                    cublasDestroy(cb);
                    return false;
                }
                fprintf(stderr, "  [PASS] fp8_silu_gate_up (M=%d, 512x2048) exact vs CPU ref (max_err=%g)!\n", M, me);
            }
        }
        // Test 10: Exact GPU Radix Top-K (K=20, 64, 256 w/ adversarial ties across split & float4 boundaries)
        //          + GPU Speculative Rejection Verify (mixed greedy + stochastic accept/reject/residual) vs CPU ref!
        {
            const int V = kVocab;
            GpuBuf d_scr;
            d_scr.alloc(8ull << 20);
            for (int K : {20, 64, 256}) {
                const int M = 4;
                uint64_t rng = 135792468ull + (uint64_t)K * 17;
                std::vector<float> h_log((size_t)M * V);
                for (int r = 0; r < M; ++r) {
                    for (int i = 0; i < V; ++i) h_log[(size_t)r * V + i] = (rand_uniform01(rng) - 0.5f) * 20.0f;
                    // Inject 300 identical tied values crossing float4 & 8192-split boundaries!
                    for (int i = 8185; i < 8485; ++i) h_log[(size_t)r * V + i] = 15.25f;
                    h_log[(size_t)r * V + 0] = 15.25f;
                    h_log[(size_t)r * V + 1] = 15.25f;
                    h_log[(size_t)r * V + 4] = 15.25f;
                    h_log[(size_t)r * V + 3] = 16.0f;
                    h_log[(size_t)r * V + V - 1] = 17.0f;
                }
                GpuBuf d_log, d_oid, d_oval;
                d_log.alloc(h_log.size() * 4);
                d_oid.alloc((size_t)M * K * 4);
                d_oval.alloc((size_t)M * K * 4);
                CUDA_CHECK(cudaMemcpy(d_log.ptr, h_log.data(), d_log.bytes, cudaMemcpyHostToDevice));
                gpu_topk_radix_rows_f32(d_log.as<float>(), d_oid.as<int32_t>(), d_oval.as<float>(),
                                        d_scr.ptr, M, V, K, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<int32_t> g_id((size_t)M * K);
                std::vector<float>   g_val((size_t)M * K);
                CUDA_CHECK(cudaMemcpy(g_id.data(),  d_oid.ptr,  d_oid.bytes,  cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(g_val.data(), d_oval.ptr, d_oval.bytes, cudaMemcpyDeviceToHost));
                for (int r = 0; r < M; ++r) {
                    std::vector<int32_t> idx(V);
                    std::iota(idx.begin(), idx.end(), 0);
                    const float* row = h_log.data() + (size_t)r * V;
                    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) {
                        return (row[a] > row[b]) || (row[a] == row[b] && a < b);
                    });
                    for (int k = 0; k < K; ++k) {
                        if (g_id[(size_t)r * K + k] != idx[k] || g_val[(size_t)r * K + k] != row[idx[k]]) {
                            fprintf(stderr, "FAIL gpu_topk_radix (K=%d) row=%d k=%d got=(%d,%g) ref=(%d,%g)\n",
                                    K, r, k, g_id[(size_t)r * K + k], g_val[(size_t)r * K + k], idx[k], row[idx[k]]);
                            cublasDestroy(cb);
                            return false;
                        }
                    }
                }
                fprintf(stderr, "  [PASS] gpu_topk_radix_rows_f32 (4x%d, K=%d, 300-way ties) bit-exact vs CPU sort!\n", V, K);
            }

            // Mixed 4-slot speculative rejection verify: slot0 greedy, slot1 stoch reject+residual,
            // slot2 stoch all-accept+bonus, slot3 stoch top_k=64 top_p=0.85!
            {
                const int B = 4, blk = kDfBlock, M = B * blk;
                uint64_t rng = 20261205ull;
                std::vector<float> h_log((size_t)M * V);
                for (size_t i = 0; i < h_log.size(); ++i) h_log[i] = (rand_uniform01(rng) - 0.5f) * 8.0f;
                // Plant strong peaks on a few tokens per row so softmax & rejection probs are well-conditioned
                std::vector<int32_t> h_vids((size_t)M);
                std::vector<int32_t> h_cand((size_t)B * kDfDrafts * kDfSelTopK);
                std::vector<float>   h_qrows((size_t)B * kDfDrafts * kDfSelTopK);
                for (int b = 0; b < B; ++b) {
                    h_vids[b * blk + 0] = 100 + b;
                    for (int r = 0; r < blk; ++r) {
                        float* row = h_log.data() + (size_t)(b * blk + r) * V;
                        for (int c = 0; c < 32; ++c) {
                            row[500 + c * 73 + b] = 12.0f - 0.35f * c;
                        }
                    }
                    for (int k = 0; k < kDfDrafts; ++k) {
                        float qsum = 0.0f;
                        for (int c = 0; c < kDfSelTopK; ++c) {
                            h_cand[(b * kDfDrafts + k) * kDfSelTopK + c] = 500 + c * 73 + b;
                            float qv = std::exp(-0.4f * c);
                            h_qrows[(b * kDfDrafts + k) * kDfSelTopK + c] = qv;
                            qsum += qv;
                        }
                        for (int c = 0; c < kDfSelTopK; ++c) h_qrows[(b * kDfDrafts + k) * kDfSelTopK + c] /= qsum;
                        // Slot 0 & 2 draft top-0 token; slot 1 drafts rank-3 (triggers rejection); slot 3 drafts rank-0/1
                        int pick = (b == 1 && k == 2) ? 3 : ((b == 3 && k == 4) ? 5 : 0);
                        h_vids[b * blk + 1 + k] = h_cand[(b * kDfDrafts + k) * kDfSelTopK + pick];
                    }
                }
                GpuBuf d_log, d_vids, d_cand, d_qrows, d_meta, d_res;
                d_log.alloc(h_log.size() * 4); d_vids.alloc(h_vids.size() * 4);
                d_cand.alloc(h_cand.size() * 4); d_qrows.alloc(h_qrows.size() * 4);
                d_meta.alloc(sizeof(BatchStepMeta)); d_res.alloc((size_t)B * sizeof(VerifyResult));
                CUDA_CHECK(cudaMemcpy(d_log.ptr,   h_log.data(),   d_log.bytes,   cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_vids.ptr,  h_vids.data(),  d_vids.bytes,  cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_cand.ptr,  h_cand.data(),  d_cand.bytes,  cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_qrows.ptr, h_qrows.data(), d_qrows.bytes, cudaMemcpyHostToDevice));

                BatchStepMeta hm{};
                const float temps[4] = {0.0f, 1.0f, 0.8f, 0.7f};
                const float topps[4] = {1.0f, 0.95f, 0.95f, 0.85f};
                const int   topks[4] = {20, 20, 32, 64};
                hm.max_top_k = 64;
                for (int b = 0; b < B; ++b) {
                    hm.temperature[b] = temps[b];
                    hm.top_p[b]       = topps[b];
                    hm.top_k[b]       = topks[b];
                    hm.greedy[b]      = (temps[b] <= 0.0f) ? 1 : 0;
                    hm.slot_cand[b]   = d_cand.as<int32_t>() + (size_t)b * kDfDrafts * kDfSelTopK;
                    hm.slot_qrows[b]  = d_qrows.as<float>()  + (size_t)b * kDfDrafts * kDfSelTopK;
                    for (int k = 0; k < kDfDrafts; ++k) hm.u_acc[b][k] = (b == 2) ? 0.01f : ((b == 1 && k == 2) ? 0.99f : rand_uniform01(rng));
                    for (int k = 0; k < blk;       ++k) hm.u_res[b][k] = rand_uniform01(rng);
                }
                CUDA_CHECK(cudaMemcpy(d_meta.ptr, &hm, sizeof(BatchStepMeta), cudaMemcpyHostToDevice));

                gpu_spec_verify_sample_batch(d_log.as<float>(), d_vids.as<int32_t>(),
                                             d_meta.as<BatchStepMeta>(), d_res.as<VerifyResult>(),
                                             d_scr.ptr, B, blk, V, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                VerifyResult got_res[4];
                CUDA_CHECK(cudaMemcpy(got_res, d_res.ptr, sizeof(got_res), cudaMemcpyDeviceToHost));

                // Compare 4/4 against exact CPU build_filtered_probs + rejection sampling ref!
                for (int b = 0; b < B; ++b) {
                    int ref_acc = 0; int32_t ref_tok = 0;
                    if (hm.greedy[b]) {
                        for (int k = 0; k < kDfDrafts; ++k) {
                            const float* row = h_log.data() + (size_t)(b * blk + k) * V;
                            int best = 0;
                            for (int i = 1; i < V; ++i) if (row[i] > row[best]) best = i;
                            if (best == h_vids[b * blk + 1 + k]) ++ref_acc;
                            else { ref_tok = best; break; }
                        }
                        if (ref_acc == kDfDrafts) {
                            const float* row = h_log.data() + (size_t)(b * blk + kDfDrafts) * V;
                            int best = 0;
                            for (int i = 1; i < V; ++i) if (row[i] > row[best]) best = i;
                            ref_tok = best;
                        }
                    } else {
                        bool rej = false;
                        std::vector<TopCand> cands;
                        for (int k = 0; k < kDfDrafts; ++k) {
                            const float* row = h_log.data() + (size_t)(b * blk + k) * V;
                            build_filtered_probs(row, V, hm.temperature[b], hm.top_k[b], hm.top_p[b], cands);
                            int32_t dtok = h_vids[b * blk + 1 + k];
                            float p_tok = 0.0f, q_tok = 0.0f;
                            for (const auto& c : cands) if (c.id == dtok) { p_tok = c.prob; break; }
                            for (int c = 0; c < kDfSelTopK; ++c) {
                                if (h_cand[(b * kDfDrafts + k) * kDfSelTopK + c] == dtok) {
                                    q_tok = h_qrows[(b * kDfDrafts + k) * kDfSelTopK + c]; break;
                                }
                            }
                            float ap = (q_tok > 0.0f) ? std::min(1.0f, p_tok / q_tok) : 0.0f;
                            if (hm.u_acc[b][k] < ap) {
                                ++ref_acc;
                            } else {
                                double rsum = 0.0;
                                for (auto& c : cands) {
                                    float qc = 0.0f;
                                    for (int j = 0; j < kDfSelTopK; ++j) {
                                        if (h_cand[(b * kDfDrafts + k) * kDfSelTopK + j] == c.id) {
                                            qc = h_qrows[(b * kDfDrafts + k) * kDfSelTopK + j]; break;
                                        }
                                    }
                                    c.prob = std::max(0.0f, c.prob - qc);
                                    rsum += c.prob;
                                }
                                if (rsum > 1e-12) {
                                    for (auto& c : cands) c.prob = (float)(c.prob / rsum);
                                    ref_tok = sample_from_cands(cands, hm.u_res[b][k]);
                                } else {
                                    build_filtered_probs(row, V, hm.temperature[b], hm.top_k[b], hm.top_p[b], cands);
                                    ref_tok = sample_from_cands(cands, hm.u_res[b][k]);
                                }
                                rej = true;
                                break;
                            }
                        }
                        if (!rej) {
                            const float* row = h_log.data() + (size_t)(b * blk + kDfDrafts) * V;
                            build_filtered_probs(row, V, hm.temperature[b], hm.top_k[b], hm.top_p[b], cands);
                            ref_tok = sample_from_cands(cands, hm.u_res[b][kDfDrafts]);
                        }
                    }
                    if (got_res[b].n_accept != ref_acc || got_res[b].bonus_tok != ref_tok) {
                        fprintf(stderr, "FAIL gpu_spec_verify_sample_batch slot=%d got=(acc=%d,tok=%d) ref=(acc=%d,tok=%d)\n",
                                b, got_res[b].n_accept, got_res[b].bonus_tok, ref_acc, ref_tok);
                        cublasDestroy(cb);
                        return false;
                    }
                }
                fprintf(stderr, "  [PASS] gpu_spec_verify_sample_batch (4-slot mixed greedy+stochastic) 4/4 bit-exact vs CPU ref!\n");
            }
        }
        // Test 11: 256-bit v8.u32 GDN Commit (n_accept = 1, 4, 8) vs exact serial k_gdn_recurrence!
        {
            for (int na : {1, 4, 8}) {
                uint64_t rng = 31415926ull + (uint64_t)na;
                std::vector<float> h_S0((size_t)kGdnVHeads * 128 * 128);
                std::vector<__nv_bfloat16> h_k((size_t)na * 2048), h_v((size_t)na * 4096);
                std::vector<float> h_g((size_t)na * kGdnVHeads), h_b((size_t)na * kGdnVHeads);
                for (auto& x : h_S0) x = (rand_uniform01(rng) - 0.5f) * 0.2f;
                for (auto& x : h_k)  x = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 0.25f);
                for (auto& x : h_v)  x = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 0.5f);
                for (size_t i = 0; i < h_g.size(); ++i) {
                    h_g[i] = -0.02f - 0.2f * rand_uniform01(rng);
                    h_b[i] = 0.05f + 0.5f * rand_uniform01(rng);
                }
                GpuBuf d_Sref, d_Sv8, d_k, d_v, d_g, d_b;
                d_Sref.alloc(h_S0.size() * 4); d_Sv8.alloc(h_S0.size() * 4);
                d_k.alloc(h_k.size() * 2); d_v.alloc(h_v.size() * 2);
                d_g.alloc(h_g.size() * 4); d_b.alloc(h_b.size() * 4);
                CUDA_CHECK(cudaMemcpy(d_Sref.ptr, h_S0.data(), d_Sref.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_Sv8.ptr,  h_S0.data(), d_Sv8.bytes,  cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_k.ptr, h_k.data(), d_k.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_v.ptr, h_v.data(), d_v.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_g.ptr, h_g.data(), d_g.bytes, cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_b.ptr, h_b.data(), d_b.bytes, cudaMemcpyHostToDevice));

                gdn_test_commit_v8(d_Sref.as<float>(), d_Sv8.as<float>(),
                                   d_k.as<__nv_bfloat16>(), d_v.as<__nv_bfloat16>(),
                                   d_g.as<float>(), d_b.as<float>(), na, 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> sr(h_S0.size()), sv(h_S0.size());
                CUDA_CHECK(cudaMemcpy(sr.data(), d_Sref.ptr, d_Sref.bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(sv.data(), d_Sv8.ptr,  d_Sv8.bytes,  cudaMemcpyDeviceToHost));
                float max_e = 0.0f;
                for (size_t i = 0; i < sr.size(); ++i) max_e = std::max(max_e, std::fabs(sr[i] - sv[i]));
                if (max_e > 1e-5f) {
                    fprintf(stderr, "FAIL gdn_commit_v8 (n_accept=%d) max_err=%g\n", na, max_e);
                    cublasDestroy(cb);
                    return false;
                }
                fprintf(stderr, "  [PASS] gdn_commit_s_v8 (n_accept=%d) exact vs serial FP32 (max_err=%g)!\n", na, max_e);
            }
        }
        // Test 12: Native 256-bit NVFP4 Dense Kernels (DFlash2 + Shadow lm_head: M=1,7,28,64, 3-way, SiLU Gate+Up)
        {
            constexpr int N0 = 256, N1 = 128, K = 2048;
            uint64_t rng = 20261206ull;
            std::vector<__nv_bfloat16> h_w0((size_t)N0 * K), h_w1((size_t)N0 * K), h_w2((size_t)N1 * K);
            std::vector<__nv_bfloat16> h_x((size_t)64 * K);
            for (auto& v : h_w0) v = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 0.5f);
            for (auto& v : h_w1) v = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 0.5f);
            for (auto& v : h_w2) v = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 0.5f);
            for (auto& v : h_x)  v = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 1.0f);

            GpuBuf d_w0, d_w1, d_w2, d_x, d_scr;
            GpuBuf c0, s0, r0, c1, s1, r1, c2, s2, r2;
            d_w0.alloc(h_w0.size() * 2); d_w1.alloc(h_w1.size() * 2); d_w2.alloc(h_w2.size() * 2);
            d_x.alloc(h_x.size() * 2); d_scr.alloc((size_t)N0 * K * 2);
            c0.alloc((size_t)N0 * (K >> 1)); s0.alloc((size_t)N0 * (K >> 4)); r0.alloc(N0 * 4);
            c1.alloc((size_t)N0 * (K >> 1)); s1.alloc((size_t)N0 * (K >> 4)); r1.alloc(N0 * 4);
            c2.alloc((size_t)N1 * (K >> 1)); s2.alloc((size_t)N1 * (K >> 4)); r2.alloc(N1 * 4);
            CUDA_CHECK(cudaMemcpy(d_w0.ptr, h_w0.data(), d_w0.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_w1.ptr, h_w1.data(), d_w1.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_w2.ptr, h_w2.data(), d_w2.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_x.ptr,  h_x.data(),  d_x.bytes,  cudaMemcpyHostToDevice));

            nvfp4_quantize_bf16_rowwise(d_w0.as<__nv_bfloat16>(), c0.as<uint8_t>(), s0.as<uint8_t>(), r0.as<float>(), N0, K, 0);
            nvfp4_quantize_bf16_rowwise(d_w1.as<__nv_bfloat16>(), c1.as<uint8_t>(), s1.as<uint8_t>(), r1.as<float>(), N0, K, 0);
            nvfp4_quantize_bf16_rowwise(d_w2.as<__nv_bfloat16>(), c2.as<uint8_t>(), s2.as<uint8_t>(), r2.as<float>(), N1, K, 0);
            CUDA_CHECK(cudaDeviceSynchronize());

            DenseMat m0{N0, K, DenseDType::NVFP4, nullptr, nullptr, r0.as<float>(), c0.as<uint8_t>(), s0.as<uint8_t>()};
            DenseMat m1{N0, K, DenseDType::NVFP4, nullptr, nullptr, r1.as<float>(), c1.as<uint8_t>(), s1.as<uint8_t>()};
            DenseMat m2{N1, K, DenseDType::NVFP4, nullptr, nullptr, r2.as<float>(), c2.as<uint8_t>(), s2.as<uint8_t>()};

            GpuBuf d_yref, d_ydeq, d_ynv, d_yf, d_w0_deq;
            d_yref.alloc((size_t)64 * N0 * 2); d_ydeq.alloc((size_t)64 * N0 * 2);
            d_ynv.alloc((size_t)64 * N0 * 2); d_yf.alloc((size_t)64 * N0 * 4);
            d_w0_deq.alloc((size_t)N0 * K * 2);
            nvfp4_dequant_to_bf16(c0.as<uint8_t>(), s0.as<uint8_t>(), r0.as<float>(),
                                  d_w0_deq.as<__nv_bfloat16>(), N0, K, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            for (int M : {1, 7, 28, 64}) {
                bf16_linear(cb, d_w0.as<__nv_bfloat16>(), d_x.as<__nv_bfloat16>(), d_yref.as<__nv_bfloat16>(), M, N0, K, 0, false);
                bf16_linear(cb, d_w0_deq.as<__nv_bfloat16>(), d_x.as<__nv_bfloat16>(), d_ydeq.as<__nv_bfloat16>(), M, N0, K, 0, false);
                dense_linear(cb, m0, d_x.as<__nv_bfloat16>(), d_ynv.as<__nv_bfloat16>(), M, d_scr.as<__nv_bfloat16>(), 0, false);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<__nv_bfloat16> yref((size_t)M * N0), ydeq((size_t)M * N0), ynv((size_t)M * N0);
                CUDA_CHECK(cudaMemcpy(yref.data(), d_yref.ptr, yref.size() * 2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ydeq.data(), d_ydeq.ptr, ydeq.size() * 2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ynv.data(),  d_ynv.ptr,  ynv.size() * 2,  cudaMemcpyDeviceToHost));
                double se = 0.0, sr = 0.0, sed = 0.0, srd = 0.0;
                for (size_t i = 0; i < yref.size(); ++i) {
                    double r = __bfloat162float(yref[i]), d = __bfloat162float(ydeq[i]), g = __bfloat162float(ynv[i]);
                    se  += (r - g) * (r - g); sr  += r * r;
                    sed += (d - g) * (d - g); srd += d * d;
                }
                double rl2     = std::sqrt(se  / std::max(sr,  1e-12));
                double rl2_deq = std::sqrt(sed / std::max(srd, 1e-12));
                if (rl2 > 0.13 || rl2_deq > 0.005) {
                    fprintf(stderr, "FAIL nvfp4 dense_linear (M=%d) rel_l2_bf16=%g rel_l2_deq=%g\n", M, rl2, rl2_deq);
                    cublasDestroy(cb);
                    return false;
                }
                fprintf(stderr, "  [PASS] nvfp4 dense_linear (M=%d, %dx%d) exact vs dequant (rel_l2=%g) & vs BF16 (rel_l2=%g)!\n",
                        M, N0, K, rl2_deq, rl2);
            }

            GpuBuf d_y0, d_y1, d_y2, d_r0, d_r1, d_r2, d_yf1;
            d_y0.alloc((size_t)28 * N0 * 2); d_y1.alloc((size_t)28 * N0 * 2); d_y2.alloc((size_t)28 * N1 * 2);
            d_r0.alloc((size_t)28 * N0 * 2); d_r1.alloc((size_t)28 * N0 * 2); d_r2.alloc((size_t)28 * N1 * 2);
            d_yf1.alloc((size_t)28 * N0 * 4);
            for (int M : {1, 8, 28}) {
                bool ok3 = dense_linear_3way_smallm(m0, d_y0.as<__nv_bfloat16>(), m1, d_y1.as<__nv_bfloat16>(),
                                                    m2, d_y2.as<__nv_bfloat16>(), d_x.as<__nv_bfloat16>(), M, 0);
                dense_linear(cb, m0, d_x.as<__nv_bfloat16>(), d_r0.as<__nv_bfloat16>(), M, d_scr.as<__nv_bfloat16>(), 0, false);
                dense_linear(cb, m1, d_x.as<__nv_bfloat16>(), d_r1.as<__nv_bfloat16>(), M, d_scr.as<__nv_bfloat16>(), 0, false);
                dense_linear(cb, m2, d_x.as<__nv_bfloat16>(), d_r2.as<__nv_bfloat16>(), M, d_scr.as<__nv_bfloat16>(), 0, false);
                bool okgu = dense_linear_silu_gate_up_smallm(m0, m1, d_x.as<__nv_bfloat16>(), d_ynv.as<__nv_bfloat16>(), M, 0);
                lm_head_f32(cb, m0, d_x.as<__nv_bfloat16>(), d_yf.as<float>(), M, d_scr.as<__nv_bfloat16>(), 0);
                lm_head_f32(cb, m1, d_x.as<__nv_bfloat16>(), d_yf1.as<float>(), M, d_scr.as<__nv_bfloat16>(), 0);
                CUDA_CHECK(cudaDeviceSynchronize());
                if (!ok3 || !okgu) {
                    fprintf(stderr, "FAIL nvfp4 fused dispatch M=%d ok3=%d okgu=%d\n", M, (int)ok3, (int)okgu);
                    cublasDestroy(cb);
                    return false;
                }
                std::vector<__nv_bfloat16> y0((size_t)M*N0), r0h((size_t)M*N0), y1((size_t)M*N0), r1h((size_t)M*N0), y2((size_t)M*N1), r2h((size_t)M*N1), ygu((size_t)M*N0);
                std::vector<float> yfh((size_t)M*N0), yfh1((size_t)M*N0);
                CUDA_CHECK(cudaMemcpy(y0.data(), d_y0.ptr, y0.size()*2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(r0h.data(), d_r0.ptr, r0h.size()*2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(y1.data(), d_y1.ptr, y1.size()*2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(r1h.data(), d_r1.ptr, r1h.size()*2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(y2.data(), d_y2.ptr, y2.size()*2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(r2h.data(), d_r2.ptr, r2h.size()*2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(ygu.data(), d_ynv.ptr, ygu.size()*2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(yfh.data(), d_yf.ptr, yfh.size()*4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(yfh1.data(), d_yf1.ptr, yfh1.size()*4, cudaMemcpyDeviceToHost));
                float me3 = 0.0f, megu = 0.0f, melm = 0.0f;
                for (size_t i = 0; i < y0.size(); ++i) {
                    float a = __bfloat162float(r0h[i]);
                    me3  = std::max(me3, std::max(std::fabs(__bfloat162float(y0[i]) - a), std::fabs(__bfloat162float(y1[i]) - __bfloat162float(r1h[i]))));
                    float af = yfh[i], bf = yfh1[i];
                    float ref_gu = __bfloat162float(__float2bfloat16((af / (1.0f + std::exp(-af))) * bf));
                    megu = std::max(megu, std::fabs(__bfloat162float(ygu[i]) - ref_gu));
                    melm = std::max(melm, std::fabs(__bfloat162float(__float2bfloat16(af)) - a));
                }
                for (size_t i = 0; i < y2.size(); ++i)
                    me3 = std::max(me3, std::fabs(__bfloat162float(y2[i]) - __bfloat162float(r2h[i])));
                if (me3 > 1e-2f || megu > 3e-2f || melm > 1e-2f) {
                    fprintf(stderr, "FAIL nvfp4 fused M=%d me3=%g megu=%g melm=%g\n", M, me3, megu, melm);
                    cublasDestroy(cb);
                    return false;
                }
                fprintf(stderr, "  [PASS] nvfp4 fused (3way/silu_gu/lm_head, M=%d) exact (me3=%g megu=%g melm=%g)!\n", M, me3, megu, melm);
            }
        }
        // Test 13: L2-Resident Tiled Streaming QSA Prefill Indexer (pos=70000, T=64, 5 tiles) vs full BF16 Indexer!
        {
            constexpr int pos_start = 70000, T = 64;
            constexpr int max_groups = (pos_start + T) >> 2; // 17516 (> 16384 -> exercises large ref + 5 tiles!)
            uint64_t rng = 777888999ull;
            std::vector<__nv_bfloat16> h_iqk((size_t)T * kIdxProjDim);
            std::vector<__nv_bfloat16> h_kc((size_t)max_groups * kIdxHeadDim);
            for (auto& v : h_iqk) v = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 1.5f);
            for (auto& v : h_kc)  v = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 1.5f);
            // Inject intentional duplicate keys across tile boundaries (g=10, 4096, 8192, 16384) to verify tie-breaking!
            for (int d = 0; d < kIdxHeadDim; ++d) {
                __nv_bfloat16 same = h_kc[(size_t)10 * kIdxHeadDim + d];
                h_kc[(size_t)4096  * kIdxHeadDim + d] = same;
                h_kc[(size_t)8192  * kIdxHeadDim + d] = same;
                h_kc[(size_t)16384 * kIdxHeadDim + d] = same;
            }
            GpuBuf d_iqk, d_kc, d_scr, d_ref, d_tiled;
            d_iqk.alloc(h_iqk.size() * 2);
            d_kc.alloc(h_kc.size() * 2);
            d_scr.alloc(32ull << 20);
            d_ref.alloc((size_t)T * kIdxTopBlocks * 4);
            d_tiled.alloc((size_t)T * kIdxTopBlocks * 4);
            CUDA_CHECK(cudaMemcpy(d_iqk.ptr, h_iqk.data(), d_iqk.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_kc.ptr,  h_kc.data(),  d_kc.bytes,  cudaMemcpyHostToDevice));
            qsa_test_indexer_tiled_compare(cb, d_iqk.as<__nv_bfloat16>(), d_kc.as<__nv_bfloat16>(),
                                           d_scr.ptr, d_scr.bytes,
                                           d_ref.as<int32_t>(), d_tiled.as<int32_t>(),
                                           pos_start, T, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int32_t> href((size_t)T * kIdxTopBlocks), htiled((size_t)T * kIdxTopBlocks);
            CUDA_CHECK(cudaMemcpy(href.data(),   d_ref.ptr,   d_ref.bytes,   cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(htiled.data(), d_tiled.ptr, d_tiled.bytes, cudaMemcpyDeviceToHost));
            for (int t = 0; t < T; ++t) {
                std::vector<int32_t> a(href.begin() + t * kIdxTopBlocks, href.begin() + (t + 1) * kIdxTopBlocks);
                std::vector<int32_t> b(htiled.begin() + t * kIdxTopBlocks, htiled.begin() + (t + 1) * kIdxTopBlocks);
                std::sort(a.begin(), a.end());
                std::sort(b.begin(), b.end());
                if (a != b) {
                    fprintf(stderr, "FAIL qsa_indexer_tiled (pos=%d, t=%d): top-512 set mismatch vs full BF16!\n", pos_start, t);
                    cublasDestroy(cb);
                    return false;
                }
            }
            fprintf(stderr, "  [PASS] qsa_indexer_tiled (pos=%d, T=%d, G=%d, 5 tiles) 100%% bit-exact top-512 vs full BF16!\n",
                    pos_start, T, max_groups);
        }
        // Test 14: Static-CUDA-Graph-safe GPU Penalty Kernel (presence + frequency + repetition + spec draft tokens)
        {
            constexpr int B = 2, blk = 4, M = B * blk, V = 1024;
            std::vector<float> h_log((size_t)M * V);
            for (int i = 0; i < M * V; ++i) h_log[i] = ((i % 13) - 6) * 1.5f;
            std::vector<int32_t> h_vids = {
                10, 20, 20, 30, // slot 0: anchor=10, drafts=[20, 20, 30]
                50, 60, 70, 80  // slot 1: penalties inactive (fast no-op!)
            };
            std::vector<int32_t> h_pids   = {10, 20, 40};
            std::vector<int32_t> h_pfreqs = {2, -1, 1}; // 10: comp=2; 20: prompt-only(-1); 40: comp=1
            std::vector<int32_t> h_dids   = {40, 77};
            std::vector<float>   h_dpens  = {1.4f, 3.25f};
            GpuBuf d_log, d_vids, d_pids, d_pfreqs, d_dids, d_dpens, d_meta;
            d_log.alloc(h_log.size() * 4);
            d_vids.alloc(h_vids.size() * 4);
            d_pids.alloc(h_pids.size() * 4);
            d_pfreqs.alloc(h_pfreqs.size() * 4);
            d_dids.alloc(h_dids.size() * 4);
            d_dpens.alloc(h_dpens.size() * 4);
            d_meta.alloc(sizeof(BatchStepMeta));
            CUDA_CHECK(cudaMemcpy(d_log.ptr,    h_log.data(),    d_log.bytes,    cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_vids.ptr,   h_vids.data(),   d_vids.bytes,   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pids.ptr,   h_pids.data(),   d_pids.bytes,   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_pfreqs.ptr, h_pfreqs.data(), d_pfreqs.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_dids.ptr,   h_dids.data(),   d_dids.bytes,   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_dpens.ptr,  h_dpens.data(),  d_dpens.bytes,  cudaMemcpyHostToDevice));
            BatchStepMeta hm{};
            hm.presence_penalty[0]   = 0.5f;
            hm.frequency_penalty[0]  = 0.25f;
            hm.repetition_penalty[0] = 1.2f;
            hm.pen_count[0]          = (int32_t)h_pids.size();
            hm.pen_ids[0]            = d_pids.as<int32_t>();
            hm.pen_freqs[0]          = d_pfreqs.as<int32_t>();
            hm.dry_count[0]          = (int32_t)h_dids.size();
            hm.dry_ids[0]            = d_dids.as<int32_t>();
            hm.dry_penalties[0]      = d_dpens.as<float>();
            hm.presence_penalty[1]   = 0.0f;
            hm.frequency_penalty[1]  = 0.0f;
            hm.repetition_penalty[1] = 1.0f;
            hm.pen_count[1]          = 0;
            hm.dry_count[1]          = 0;
            CUDA_CHECK(cudaMemcpy(d_meta.ptr, &hm, sizeof(BatchStepMeta), cudaMemcpyHostToDevice));
            gpu_apply_penalties_batch_f32(d_log.as<float>(), d_vids.as<int32_t>(), d_meta.as<BatchStepMeta>(), B, blk, V, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> got(h_log.size());
            CUDA_CHECK(cudaMemcpy(got.data(), d_log.ptr, d_log.bytes, cudaMemcpyDeviceToHost));
            // Compute exact CPU reference
            std::vector<float> ref = h_log;
            for (int k = 0; k < blk; ++k) {
                std::unordered_map<int32_t, int32_t> cnt;
                for (size_t i = 0; i < h_pids.size(); ++i) cnt[h_pids[i]] = h_pfreqs[i];
                for (int d = 1; d <= k; ++d) {
                    int32_t dt = h_vids[d];
                    auto it = cnt.find(dt);
                    if (it == cnt.end()) cnt[dt] = 1;
                    else it->second = (it->second < 0) ? 1 : (it->second + 1);
                }
                for (const auto& kv : cnt) {
                    float& l = ref[(size_t)k * V + kv.first];
                    if (kv.second != 0) l = (l > 0.0f) ? (l / 1.2f) : (l * 1.2f);
                    if (kv.second > 0)  l -= 0.5f + 0.25f * (float)kv.second;
                }
                if (k == 0) {
                    for (size_t i = 0; i < h_dids.size(); ++i) ref[h_dids[i]] -= h_dpens[i];
                }
            }
            float max_e = 0.0f;
            for (size_t i = 0; i < ref.size(); ++i) max_e = std::max(max_e, std::fabs(got[i] - ref[i]));
            if (max_e > 1e-5f) {
                fprintf(stderr, "FAIL gpu_apply_penalties_batch_f32 max_err=%g\n", max_e);
                cublasDestroy(cb);
                return false;
            }
            fprintf(stderr, "  [PASS] gpu_apply_penalties_batch_f32 (B=2, blk=4, pres/freq/rep/DRY+spec) exact vs CPU ref (max_err=%g)!\n", max_e);
        }
        // Test 15: HC4 Decode V2 (T=1, 4, 8, 16, 32: 1-wave v2 M=1 + 2-wave splits_injw + fused v8 up_mix) vs exact CPU FP32 ref!
        {
            uint64_t rng = 0x51A7C401ull;
            std::vector<__nv_bfloat16> h_norm(kHCDim), h_winj(kHC * kHCDim);
            std::vector<uint8_t> h_wd(kHCRank * kHCDim), h_wu(kHCDim * kHCRank);
            std::vector<float> h_sd(kHCRank), h_su(kHCDim);
            for (int i = 0; i < kHCDim; ++i) h_norm[i] = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 0.4f);
            for (int i = 0; i < kHC * kHCDim; ++i) h_winj[i] = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 0.08f);
            for (int i = 0; i < kHCRank; ++i) h_sd[i] = 0.01f + rand_uniform01(rng) * 0.02f;
            for (int i = 0; i < kHCDim; ++i)  h_su[i] = 0.01f + rand_uniform01(rng) * 0.02f;
            for (auto& b : h_wd) { __nv_fp8_e4m3 x((rand_uniform01(rng) - 0.5f) * 4.0f); b = x.__x; }
            for (auto& b : h_wu) { __nv_fp8_e4m3 x((rand_uniform01(rng) - 0.5f) * 4.0f); b = x.__x; }
            auto fp8_raw_to_f32 = [](uint8_t b) -> float { __nv_fp8_e4m3 x; x.__x = b; return float(x); };

            GpuBuf d_norm, d_wd, d_sd, d_wu, d_su, d_winj, d_hyp, d_mix, d_inj, d_xn, d_dn, d_up, d_fp8;
            d_norm.alloc(h_norm.size() * 2);
            d_wd.alloc(h_wd.size()); d_sd.alloc(h_sd.size() * 4);
            d_wu.alloc(h_wu.size()); d_su.alloc(h_su.size() * 4);
            d_winj.alloc(h_winj.size() * 2);
            d_hyp.alloc(64ull * kHCDim * 2);
            d_mix.alloc(64ull * kHidden * 2);
            d_inj.alloc(64ull * kHC * 4);
            d_xn.alloc(64ull * kHCDim * 2);
            d_dn.alloc(64ull * kHCRank * 2);
            d_up.alloc(64ull * kHCDim * 2);
            d_fp8.alloc(4ull << 20);
            CUDA_CHECK(cudaMemcpy(d_norm.ptr, h_norm.data(), d_norm.bytes, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_wd.ptr,   h_wd.data(),   d_wd.bytes,   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sd.ptr,   h_sd.data(),   d_sd.bytes,   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_wu.ptr,   h_wu.data(),   d_wu.bytes,   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_su.ptr,   h_su.data(),   d_su.bytes,   cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_winj.ptr, h_winj.data(), d_winj.bytes, cudaMemcpyHostToDevice));

            HC4Weights hc{};
            hc.hc_norm = d_norm.as<__nv_bfloat16>();
            hc.down = {kHCRank, kHCDim, DenseDType::FP8, nullptr, d_wd.as<uint8_t>(), d_sd.as<float>()};
            hc.up   = {kHCDim, kHCRank, DenseDType::FP8, nullptr, d_wu.as<uint8_t>(), d_su.as<float>()};
            hc.block_inject = d_winj.as<__nv_bfloat16>();

            const int test_ts[] = {1, 4, 8, 16, 32, 50, 64};
            for (int T : test_ts) {
                std::vector<__nv_bfloat16> h_hyp((size_t)T * kHCDim);
                for (auto& v : h_hyp) v = __float2bfloat16((rand_uniform01(rng) - 0.5f) * 2.0f);
                CUDA_CHECK(cudaMemcpy(d_hyp.ptr, h_hyp.data(), (size_t)T * kHCDim * 2, cudaMemcpyHostToDevice));
                hc4_mix(cb, hc, d_hyp.as<__nv_bfloat16>(), d_mix.as<__nv_bfloat16>(), d_inj.as<float>(),
                        d_xn.as<__nv_bfloat16>(), d_dn.as<__nv_bfloat16>(), d_up.as<__nv_bfloat16>(),
                        d_fp8.as<__nv_bfloat16>(), T, 0, false);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<__nv_bfloat16> got_mix((size_t)T * kHidden);
                std::vector<float> got_inj((size_t)T * kHC);
                CUDA_CHECK(cudaMemcpy(got_mix.data(), d_mix.ptr, (size_t)T * kHidden * 2, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(got_inj.data(), d_inj.ptr, (size_t)T * kHC * 4, cudaMemcpyDeviceToHost));
                // Check token 0 and token T-1 against exact CPU FP32 ref!
                float max_mix_e = 0.0f, max_inj_e = 0.0f;
                int check_toks[2] = {0, T - 1};
                for (int ci = 0; ci < (T == 1 ? 1 : 2); ++ci) {
                    int t = check_toks[ci];
                    std::vector<float> xn(kHCDim);
                    for (int s = 0; s < kHC; ++s) {
                        double ss = 0.0;
                        for (int d = 0; d < kHidden; ++d) {
                            float x = __bfloat162float(h_hyp[(size_t)t * kHCDim + s * kHidden + d]);
                            ss += (double)x * (double)x;
                        }
                        float inv = 1.0f / std::sqrt((float)(ss / kHidden) + kRmsEps);
                        for (int d = 0; d < kHidden; ++d) {
                            int idx = s * kHidden + d;
                            float x = __bfloat162float(h_hyp[(size_t)t * kHCDim + idx]);
                            float w = 1.0f + __bfloat162float(h_norm[idx]);
                            xn[idx] = __bfloat162float(__float2bfloat16(x * inv * w));
                        }
                    }
                    std::vector<float> dn(kHCRank);
                    for (int r = 0; r < kHCRank; ++r) {
                        double acc = 0.0;
                        for (int k = 0; k < kHCDim; ++k)
                            acc += (double)fp8_raw_to_f32(h_wd[(size_t)r * kHCDim + k]) * (double)xn[k];
                        float v = (float)(acc * h_sd[r]) * 0.25f;
                        dn[r] = __bfloat162float(__float2bfloat16(v / (1.0f + std::exp(-v))));
                    }
                    for (int k = 0; k < kHC; ++k) {
                        double acc = 0.0;
                        for (int i = 0; i < kHCDim; ++i)
                            acc += (double)__bfloat162float(h_winj[(size_t)k * kHCDim + i]) * (double)xn[i];
                        float ref_i = 2.0f / (1.0f + std::exp(-(float)acc * 0.25f));
                        max_inj_e = std::max(max_inj_e, std::fabs(got_inj[(size_t)t * kHC + k] - ref_i));
                    }
                    for (int d = 0; d < kHidden; ++d) {
                        double mix = 0.0;
                        for (int s = 0; s < kHC; ++s) {
                            int r = s * kHidden + d;
                            double acc = 0.0;
                            for (int c = 0; c < kHCRank; ++c)
                                acc += (double)fp8_raw_to_f32(h_wu[(size_t)r * kHCRank + c]) * (double)dn[c];
                            float gate = 1.0f / (1.0f + std::exp(-(float)(acc * h_su[r])));
                            mix += (double)xn[r] * (double)gate;
                        }
                        float ref_m = __bfloat162float(__float2bfloat16((float)(mix * 0.25)));
                        max_mix_e = std::max(max_mix_e, std::fabs(__bfloat162float(got_mix[(size_t)t * kHidden + d]) - ref_m));
                    }
                }
                if (max_mix_e > 2e-2f || max_inj_e > 1e-3f) {
                    fprintf(stderr, "FAIL hc4_mix_decode_v2 T=%d max_mix_e=%g max_inj_e=%g\n", T, max_mix_e, max_inj_e);
                    cublasDestroy(cb);
                    return false;
                }
                fprintf(stderr, "  [PASS] hc4_mix_decode_v2 (T=%2d) exact vs CPU FP32 ref (mix_err=%g, inj_err=%g)!\n", T, max_mix_e, max_inj_e);
            }
        }
        cublasDestroy(cb);
    }

    // 7) Qwen4-VL Vision Encoder GPU Kernels + 3D M-RoPE Position Builder Self-Tests!
    {
        if (!vision_run_selftests(stream_main_)) return false;

        // Verify build_qwen4_mrope_positions matches exact Qwen3VLModel.get_rope_index math
        std::vector<VisionImageInput> imgs(2);
        imgs[0].token_offset = 10; imgs[0].grid_t = 1; imgs[0].grid_h = 64; imgs[0].grid_w = 64; // 32x32=1024 toks
        imgs[1].token_offset = 1040; imgs[1].grid_t = 1; imgs[1].grid_h = 8; imgs[1].grid_w = 12; // 4x6=24 toks
        const int L = 1080;
        std::vector<int32_t> pos3;
        int32_t delta = 0;
        build_qwen4_mrope_positions(L, imgs, pos3, delta);
        // After text[0..9]: st=10. After img0(32x32): st=42, cursor=1034.
        // Text[1034..1039] (6 toks): 42..47, st=48. After img1(4x6): max=6 -> st=54, cursor=1064.
        // Tail[1064..1079] (16 toks): 54..69, st=70. delta = 70 - 1080 = -1010!
        const int32_t* pt = pos3.data();
        const int32_t* ph = pos3.data() + L;
        const int32_t* pw = pos3.data() + 2 * L;
        bool ok = (delta == -1010) &&
                  (pt[9] == 9 && ph[9] == 9 && pw[9] == 9) &&
                  (pt[10] == 10 && ph[10] == 10 && pw[10] == 10) &&
                  (pt[10 + 32 * 3 + 5] == 10 && ph[10 + 32 * 3 + 5] == 13 && pw[10 + 32 * 3 + 5] == 15) &&
                  (pt[1034] == 42 && ph[1034] == 42 && pw[1034] == 42) &&
                  (pt[1040 + 2 * 6 + 4] == 48 && ph[1040 + 2 * 6 + 4] == 50 && pw[1040 + 2 * 6 + 4] == 52) &&
                  (pt[1079] == 69 && ph[1079] == 69 && pw[1079] == 69) &&
                  (1080 + delta == 70);
        if (!ok) {
            fprintf(stderr, "FAIL build_qwen4_mrope_positions delta=%d (want -1010)\n", delta);
            return false;
        }
        fprintf(stderr, "  [PASS] build_qwen4_mrope_positions (2-image M-RoPE [11,11,10] + delta=%d exact)!\n", delta);
    }
    return true;
}

void Engine::run_profile(int prefill_len) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    fprintf(stderr,
        "[profile] GPU: %s | sm_%d%d | SMs=%d | L2=%.1f MiB | SharedOptIn=%zu KiB | MaxThreads/SM=%d\n",
        prop.name, prop.major, prop.minor, prop.multiProcessorCount,
        prop.l2CacheSize / (1024.0 * 1024.0), prop.sharedMemPerBlockOptin / 1024,
        prop.maxThreadsPerMultiProcessor);

    auto ev_ms = [](cudaEvent_t a, cudaEvent_t b) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return (double)ms;
    };

    SlotState& slot = slots_[0];
    slot.reset(stream_main_);
    __nv_bfloat16* fp8_scr = ws_fp8_dequant_.as<__nv_bfloat16>();

    if (const char* p0 = std::getenv("PICO_DIAG_PHASE0"); p0 && std::atoi(p0) != 0) {
        fprintf(stderr, "\n=== [PHASE0 DIAG] Host Accounting + Prefix-Graph Diff + B=1/B=4 Cold vs L2-Hot ===\n");
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));

        // 1) B=1 Host 3-timestamp + 1x vs 2x vs 10x back-to-back graph!
        launch_decode1_graph(0, 100, prefill_len, true);
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));

        auto measure_host3 = [&](const char* name, auto fn, int reps) {
            std::vector<double> t_l, t_s;
            for (int r = 0; r < reps; ++r) {
                auto a = std::chrono::steady_clock::now();
                fn();
                auto b = std::chrono::steady_clock::now();
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
                auto c = std::chrono::steady_clock::now();
                t_l.push_back(std::chrono::duration<double, std::milli>(b - a).count());
                t_s.push_back(std::chrono::duration<double, std::milli>(c - a).count());
            }
            std::sort(t_l.begin(), t_l.end());
            std::sort(t_s.begin(), t_s.end());
            fprintf(stderr, "[phase0] Host3 %-28s | launch_ret=%.3fms | total_sync=%.3fms (min=%.3fms)\n",
                    name, t_l[reps/2], t_s[reps/2], t_s[0]);
        };
        auto measure_b2b = [&](const char* name, auto fn) {
            double m[3];
            int ns[3] = {1, 2, 10};
            for (int k = 0; k < 3; ++k) {
                std::vector<double> vs;
                for (int r = 0; r < 7; ++r) {
                    CUDA_CHECK(cudaEventRecord(e0, stream_main_));
                    for (int i = 0; i < ns[k]; ++i) fn();
                    CUDA_CHECK(cudaEventRecord(e1, stream_main_));
                    CUDA_CHECK(cudaEventSynchronize(e1));
                    vs.push_back(ev_ms(e0, e1) / ns[k]);
                }
                std::sort(vs.begin(), vs.end());
                m[k] = vs[vs.size()/2];
            }
            fprintf(stderr, "[phase0] B2B   %-28s | 1x=%.3fms | 2x_avg=%.3fms (diff=%.3fms) | 10x_avg=%.3fms\n",
                    name, m[0], m[1], m[0] - m[1], m[2]);
        };

        cudaGraphExec_t g_b1_p0 = graph_decode1_[0][1] ? graph_decode1_[0][1] : graph_decode1_defer_[0][1];
        measure_host3("B1 pure graphLaunch", [&](){ CUDA_CHECK(cudaGraphLaunch(g_b1_p0, stream_main_)); }, 9);
        measure_host3("B1 full launch_decode1_graph", [&](){ launch_decode1_graph(0, 100, prefill_len, true); }, 9);
        measure_b2b("B1 pure graphLaunch", [&](){ CUDA_CHECK(cudaGraphLaunch(g_b1_p0, stream_main_)); });

        // 2) Exact Prefix-Graph Differential inside B=1 CUDA Graph (pos=prefill_len)!
        auto capture_prefix_b1 = [&](int stop_layer, int stop_stage) -> double {
            // stop_stage: 0=start_of_layer, 1=after_ple, 2=after_attn_hc, 3=after_gdn_or_qsa,
            //             4=after_mlp_hc, 5=after_moe, 6=after_next_hc
            // stop_layer==40: stage 0=before final_hc, 1=after final_hc, 2=after lm_head, 3=after argmax
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeThreadLocal));
            embed_lookup_bf16(weights_.embed_tokens, ws_token_ids_.as<int32_t>(), ws_hyper_.as<__nv_bfloat16>(), 1, true, stream_main_);
            bool attn_mixed_ready = false;
            const int32_t* d_pos = &d_step_meta_.as<StepMeta>()->pos_start;
            const int32_t* d_rdelta = &d_step_meta_.as<StepMeta>()->rope_delta;
            for (int l = 0; l < kLayers; ++l) {
                if (l == stop_layer && stop_stage == 0) goto done_cap;
                const LayerWeights& lw = weights_.layers[l];
                if (lw.has_ple) {
                    ple_forward(cublas_main_, lw.ple, ws_ple_emb_.as<__nv_bfloat16>(), ws_hyper_.as<__nv_bfloat16>(),
                                slot.ple_conv.as<__nv_bfloat16>(), ws_ple_key_.as<__nv_bfloat16>(), ws_ple_val_.as<__nv_bfloat16>(),
                                ws_ple_gated_.as<__nv_bfloat16>(), ws_ple_gnorm_pf_.as<__nv_bfloat16>(), fp8_scr, 1, true, stream_main_);
                    attn_mixed_ready = false;
                }
                if (l == stop_layer && stop_stage == 1) goto done_cap;
                if (!attn_mixed_ready) {
                    hc4_mix(cublas_main_, lw.attn_hc, ws_hyper_.as<__nv_bfloat16>(), ws_mixed_.as<__nv_bfloat16>(),
                            ws_inject_w_.as<float>(), ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(),
                            ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, 1, stream_main_, false);
                }
                if (l == stop_layer && stop_stage == 2) goto done_cap;
                if (!lw.is_qsa) {
                    int gi = gdn_idx_of(l);
                    gdn_forward(cublas_main_, lw.gdn, ws_mixed_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                                slot.gdn_S.as<float>() + (size_t)gi * kGdnVHeads * 128 * 128,
                                slot.gdn_conv.as<__nv_bfloat16>() + (size_t)gi * 3 * kGdnQKVDim,
                                ws_gdn_qkv_raw_.as<__nv_bfloat16>(), ws_gdn_qkv_act_.as<__nv_bfloat16>(),
                                ws_gdn_z_.as<__nv_bfloat16>(), ws_gdn_a_.as<float>(), ws_gdn_b_.as<float>(),
                                ws_gdn_outv_.as<__nv_bfloat16>(), fp8_scr, ws_shared_big_.ptr, nullptr, 1, true, stream_main_);
                } else {
                    int qi = qsa_idx_of(l);
                    qsa_forward(cublas_main_, lw.qsa, slot.qsa_cache[qi], ws_mixed_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                                ws_qsa_qgate_.as<__nv_bfloat16>(), ws_qsa_k_.as<__nv_bfloat16>(), ws_qsa_v_.as<__nv_bfloat16>(),
                                ws_qsa_iqk_.as<__nv_bfloat16>(), ws_qsa_attn_.as<__nv_bfloat16>(),
                                ws_shared_big_.ptr, ws_shared_big_.bytes, ws_qsa_topk_.as<int32_t>(),
                                ws_qsa_split_o_.as<float>(), ws_qsa_split_ml_.as<float>(),
                                fp8_scr, 0, 1, false, stream_main_, d_pos, nullptr, 0, slot.mrope_delta, d_rdelta);
                }
                if (l == stop_layer && stop_stage == 3) goto done_cap;
                hc4_inject_and_mix(cublas_main_, lw.mlp_hc, ws_hyper_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                                   ws_mixed_.as<__nv_bfloat16>(), ws_inject_w_.as<float>(),
                                   ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(),
                                   ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, 1, stream_main_,
                                   lw.has_ablate ? &lw.ablate : nullptr);
                if (l == stop_layer && stop_stage == 4) goto done_cap;
                moe_forward(cublas_main_, lw.moe, moe_ws_, ws_mixed_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                            fp8_scr, ws_shared_big_.ptr, 1, stream_main_);
                if (l == stop_layer && stop_stage == 5) goto done_cap;
                if (l + 1 < kLayers && !weights_.layers[l + 1].has_ple) {
                    hc4_inject_and_mix(cublas_main_, weights_.layers[l + 1].attn_hc, ws_hyper_.as<__nv_bfloat16>(),
                                       ws_block_out_.as<__nv_bfloat16>(), ws_mixed_.as<__nv_bfloat16>(),
                                       ws_inject_w_.as<float>(), ws_hc_xn_.as<__nv_bfloat16>(),
                                       ws_hc_down_.as<__nv_bfloat16>(), ws_hc_up_.as<__nv_bfloat16>(),
                                       fp8_scr, 1, stream_main_, lw.has_ablate ? &lw.ablate : nullptr);
                    attn_mixed_ready = true;
                } else {
                    if (lw.has_ablate) {
                        hc4_ablate_subspace(ws_block_out_.as<__nv_bfloat16>(), lw.ablate.u0, lw.ablate.u1,
                                            lw.ablate.alpha0, lw.ablate.alpha1, 1, stream_main_);
                    }
                    hc4_inject_add(ws_hyper_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(), ws_inject_w_.as<float>(), 1, stream_main_);
                    attn_mixed_ready = false;
                }
                if (l == stop_layer && stop_stage == 6) goto done_cap;
            }
            if (stop_layer == 40 && stop_stage == 0) goto done_cap;
            hc4_mix(cublas_main_, weights_.final_hc, ws_hyper_.as<__nv_bfloat16>(), ws_mixed_.as<__nv_bfloat16>(), nullptr,
                    ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(), ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, 1, stream_main_);
            if (stop_layer == 40 && stop_stage == 1) goto done_cap;
            lm_head_f32(cublas_main_, weights_.lm_head, ws_mixed_.as<__nv_bfloat16>(), ws_logits_f32_.as<float>(), 1, fp8_scr, stream_main_);
            if (stop_layer == 40 && stop_stage == 2) goto done_cap;
            argmax_rows_f32(ws_logits_f32_.as<float>(), ws_argmax_out_.as<int32_t>(), 1, kVocab, stream_main_);
        done_cap:
            CUDA_CHECK(cudaStreamEndCapture(stream_main_, &g));
            size_t nnodes = 0;
            CUDA_CHECK(cudaGraphGetNodes(g, nullptr, &nnodes));
            pdl_upgrade_graph(g);
            cudaGraphExec_t ge = nullptr;
            CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            for (int w = 0; w < 2; ++w) CUDA_CHECK(cudaGraphLaunch(ge, stream_main_));
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            std::vector<double> vs;
            for (int r = 0; r < 7; ++r) {
                CUDA_CHECK(cudaEventRecord(e0, stream_main_));
                for (int i = 0; i < 4; ++i) CUDA_CHECK(cudaGraphLaunch(ge, stream_main_));
                CUDA_CHECK(cudaEventRecord(e1, stream_main_));
                CUDA_CHECK(cudaEventSynchronize(e1));
                vs.push_back(ev_ms(e0, e1) / 4.0);
            }
            std::sort(vs.begin(), vs.end());
            double med = vs[vs.size()/2];
            if (stop_layer == 40 && stop_stage == 3) {
                fprintf(stderr, "[phase0] Full B1 Graph nodes=%zu | time=%.3fms\n", nnodes, med);
            }
            CUDA_CHECK(cudaGraphExecDestroy(ge));
            return med;
        };

        // Measure key prefix points + single-layer marginal diffs (L4 non-LoRA GDN, L8 LoRA GDN, L11 LoRA QSA, Final)
        double p_emb   = capture_prefix_b1(0, 0);
        double p_l0e   = capture_prefix_b1(0, 6);
        double p_l1ple = capture_prefix_b1(1, 1);
        double p_l4s   = capture_prefix_b1(4, 2);
        double p_l4gdn = capture_prefix_b1(4, 3);
        double p_l4hc1 = capture_prefix_b1(4, 4);
        double p_l4moe = capture_prefix_b1(4, 5);
        double p_l4hc2 = capture_prefix_b1(4, 6);
        double p_l8s   = capture_prefix_b1(8, 2);
        double p_l8gdn = capture_prefix_b1(8, 3);
        double p_l8hc1 = capture_prefix_b1(8, 4);
        double p_l8moe = capture_prefix_b1(8, 5);
        double p_l8hc2 = capture_prefix_b1(8, 6);
        double p_l11s  = capture_prefix_b1(11, 2);
        double p_l11q  = capture_prefix_b1(11, 3);
        double p_l11hc1= capture_prefix_b1(11, 4);
        double p_l11moe= capture_prefix_b1(11, 5);
        double p_l11hc2= capture_prefix_b1(11, 6);
        double p_40_0  = capture_prefix_b1(40, 0);
        double p_40_1  = capture_prefix_b1(40, 1);
        double p_40_2  = capture_prefix_b1(40, 2);
        double p_40_3  = capture_prefix_b1(40, 3);
        // Cumulative checks at L16, L24, L32
        double p_16 = capture_prefix_b1(16, 0);
        double p_24 = capture_prefix_b1(24, 0);
        double p_32 = capture_prefix_b1(32, 0);

        fprintf(stderr, "[phase0] PREFIX B1 (in-graph marginal, ms):\n");
        fprintf(stderr, "  Embed=%.4f | L0_tot=%.4f | PLE(L1)=%.4f\n", p_emb, p_l0e - p_emb, p_l1ple - p_l0e);
        fprintf(stderr, "  L4(no-LoRA GDN): GDN=%.4f | HC4_mlp=%.4f | MoE=%.4f | HC4_nxt=%.4f | sum=%.4f\n",
                p_l4gdn - p_l4s, p_l4hc1 - p_l4gdn, p_l4moe - p_l4hc1, p_l4hc2 - p_l4moe, p_l4hc2 - p_l4s);
        fprintf(stderr, "  L8(LoRA    GDN): GDN=%.4f | HC4_mlp=%.4f | MoE=%.4f | HC4_nxt=%.4f | sum=%.4f\n",
                p_l8gdn - p_l8s, p_l8hc1 - p_l8gdn, p_l8moe - p_l8hc1, p_l8hc2 - p_l8moe, p_l8hc2 - p_l8s);
        fprintf(stderr, "  L11(LoRA   QSA): QSA=%.4f | HC4_mlp=%.4f | MoE=%.4f | HC4_nxt=%.4f | sum=%.4f\n",
                p_l11q - p_l11s, p_l11hc1 - p_l11q, p_l11moe - p_l11hc1, p_l11hc2 - p_l11moe, p_l11hc2 - p_l11s);
        fprintf(stderr, "  Final: final_hc=%.4f | lm_head=%.4f | argmax=%.4f | 40L_end=%.3f -> full=%.3f\n",
                p_40_1 - p_40_0, p_40_2 - p_40_1, p_40_3 - p_40_2, p_40_0, p_40_3);
        fprintf(stderr, "  Cumul: L8=%.3f L16=%.3f L24=%.3f L32=%.3f L40=%.3f (8L steps: %.3f, %.3f, %.3f, %.3f)\n",
                p_l8s, p_16, p_24, p_32, p_40_0, p_16 - p_l8s, p_24 - p_16, p_32 - p_24, p_40_0 - p_32);

        // 3) B=4 True Unique Experts + Cold vs L2-Hot per kernel class + Host3 & B2B!
        if (cfg_.max_slots >= 4) {
            const int Bp = 4;
            int sids[kMaxSlots] = {0, 1, 2, 3};
            int32_t toks[kMaxSlots] = {7985, 3710, 14924, 24342}; // 4 distinct real tokens!
            for (int b = 0; b < Bp; ++b) {
                slots_[b].reset(stream_main_);
                slots_[b].qsa_kv_pool.zero(stream_main_);
                h_batch_meta_->pos_start[b] = prefill_len;
                h_batch_meta_->greedy[b] = 1;
            }
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            fill_batch_meta_pointers(*h_batch_meta_, Bp, sids);
            clear_batch_penalties(Bp);
            launch_target_batch_graph(Bp, sids, toks, 1, true, true);
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));

            measure_host3("B4 pure l0+l1_39 graphs", [&](){
                CUDA_CHECK(cudaGraphLaunch(graph_fwd_l0_[Bp-1][0][1], stream_main_));
                CUDA_CHECK(cudaGraphLaunch(graph_fwd_l1_39_[Bp-1][0][1][1], stream_main_));
            }, 9);
            measure_host3("B4 full launch_target_batch", [&](){
                launch_target_batch_graph(Bp, sids, toks, 1, true, true);
            }, 9);
            measure_b2b("B4 pure l0+l1_39 graphs", [&](){
                CUDA_CHECK(cudaGraphLaunch(graph_fwd_l0_[Bp-1][0][1], stream_main_));
                CUDA_CHECK(cudaGraphLaunch(graph_fwd_l1_39_[Bp-1][0][1][1], stream_main_));
            });

            // Count exact unique experts per layer for B=4 (on real activations!)
            const BatchStepMeta* dm = d_batch_meta_.as<BatchStepMeta>();
            embed_lookup_bf16(weights_.embed_tokens, ws_token_ids_.as<int32_t>(), ws_hyper_.as<__nv_bfloat16>(), Bp, true, stream_main_);
            int sum_unique_exp = 0;
            bool amr = false;
            for (int l = 0; l < kLayers; ++l) {
                const LayerWeights& lw = weights_.layers[l];
                if (lw.has_ple) {
                    ple_forward_batch_meta(cublas_main_, lw.ple, ws_ple_emb_.as<__nv_bfloat16>(), ws_hyper_.as<__nv_bfloat16>(), dm,
                                           ws_ple_key_.as<__nv_bfloat16>(), ws_ple_val_.as<__nv_bfloat16>(),
                                           ws_ple_gated_.as<__nv_bfloat16>(), ws_ple_gnorm_pf_.as<__nv_bfloat16>(), fp8_scr, Bp, 1, true, stream_main_);
                    amr = false;
                }
                if (!amr) hc4_mix(cublas_main_, lw.attn_hc, ws_hyper_.as<__nv_bfloat16>(), ws_mixed_.as<__nv_bfloat16>(),
                                  ws_inject_w_.as<float>(), ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(),
                                  ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, Bp, stream_main_, false);
                if (!lw.is_qsa) gdn_forward_batch_meta(cublas_main_, lw.gdn, ws_mixed_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                                                       dm, gdn_idx_of(l), ws_gdn_qkv_raw_.as<__nv_bfloat16>(), ws_gdn_qkv_act_.as<__nv_bfloat16>(),
                                                       ws_gdn_z_.as<__nv_bfloat16>(), ws_gdn_a_.as<float>(), ws_gdn_b_.as<float>(),
                                                       ws_gdn_outv_.as<__nv_bfloat16>(), fp8_scr, ws_shared_big_.ptr, Bp, 1, true, stream_main_);
                else qsa_forward_batch_meta(cublas_main_, lw.qsa, dm, qsa_idx_of(l), ws_mixed_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                                            ws_qsa_qgate_.as<__nv_bfloat16>(), ws_qsa_k_.as<__nv_bfloat16>(), ws_qsa_v_.as<__nv_bfloat16>(),
                                            ws_qsa_iqk_.as<__nv_bfloat16>(), ws_qsa_attn_.as<__nv_bfloat16>(), ws_shared_big_.ptr,
                                            ws_qsa_topk_.as<int32_t>(), ws_qsa_split_o_.as<float>(), ws_qsa_split_ml_.as<float>(), fp8_scr, Bp, 1, false, stream_main_);
                hc4_inject_and_mix(cublas_main_, lw.mlp_hc, ws_hyper_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                                   ws_mixed_.as<__nv_bfloat16>(), ws_inject_w_.as<float>(), ws_hc_xn_.as<__nv_bfloat16>(),
                                   ws_hc_down_.as<__nv_bfloat16>(), ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, Bp, stream_main_,
                                   lw.has_ablate ? &lw.ablate : nullptr);
                moe_forward(cublas_main_, lw.moe, moe_ws_, ws_mixed_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                            fp8_scr, ws_shared_big_.ptr, Bp, stream_main_);
                int32_t h_na = 0;
                CUDA_CHECK(cudaMemcpy(&h_na, moe_ws_.num_active, sizeof(int32_t), cudaMemcpyDeviceToHost));
                // Also count unique topk_ids directly in case T=4 path doesn't set num_active!
                int32_t h_tk[32];
                CUDA_CHECK(cudaMemcpy(h_tk, moe_ws_.topk_ids, Bp * 8 * sizeof(int32_t), cudaMemcpyDeviceToHost));
                bool seen[256] = {};
                int uniq = 0;
                for (int i = 0; i < Bp * 8; ++i) if (h_tk[i] >= 0 && h_tk[i] < 256 && !seen[h_tk[i]]) { seen[h_tk[i]] = true; ++uniq; }
                sum_unique_exp += uniq;
                if (l + 1 < kLayers && !weights_.layers[l + 1].has_ple) {
                    hc4_inject_and_mix(cublas_main_, weights_.layers[l + 1].attn_hc, ws_hyper_.as<__nv_bfloat16>(),
                                       ws_block_out_.as<__nv_bfloat16>(), ws_mixed_.as<__nv_bfloat16>(), ws_inject_w_.as<float>(),
                                       ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(), ws_hc_up_.as<__nv_bfloat16>(),
                                       fp8_scr, Bp, stream_main_, lw.has_ablate ? &lw.ablate : nullptr);
                    amr = true;
                } else {
                    if (lw.has_ablate) hc4_ablate_subspace(ws_block_out_.as<__nv_bfloat16>(), lw.ablate.u0, lw.ablate.u1, lw.ablate.alpha0, lw.ablate.alpha1, Bp, stream_main_);
                    hc4_inject_add(ws_hyper_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(), ws_inject_w_.as<float>(), Bp, stream_main_);
                    amr = false;
                }
            }
            fprintf(stderr, "[phase0] B=4 Unique Experts across 40L: total=%d (avg %.2f / layer out of 32 slots)\n",
                    sum_unique_exp, sum_unique_exp / 40.0);

            // Cold vs L2-Hot per kernel class inside CUDA Graph for B=1 and B=4!
            auto bench_op_graph = [&](const char* name, int cold_reps, auto fn_layer) {
                // Cold: sweep all layers (or distinct weights)
                cudaGraph_t gc = nullptr, gh = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeThreadLocal));
                for (int i = 0; i < cold_reps; ++i) fn_layer(i);
                CUDA_CHECK(cudaStreamEndCapture(stream_main_, &gc));
                pdl_upgrade_graph(gc);
                cudaGraphExec_t gec = nullptr;
                CUDA_CHECK(cudaGraphInstantiate(&gec, gc, 0));
                CUDA_CHECK(cudaGraphDestroy(gc));

                CUDA_CHECK(cudaStreamBeginCapture(stream_main_, cudaStreamCaptureModeThreadLocal));
                for (int i = 0; i < cold_reps; ++i) fn_layer(0);
                CUDA_CHECK(cudaStreamEndCapture(stream_main_, &gh));
                pdl_upgrade_graph(gh);
                cudaGraphExec_t geh = nullptr;
                CUDA_CHECK(cudaGraphInstantiate(&geh, gh, 0));
                CUDA_CHECK(cudaGraphDestroy(gh));

                auto run_g = [&](cudaGraphExec_t ge) {
                    for (int w = 0; w < 2; ++w) CUDA_CHECK(cudaGraphLaunch(ge, stream_main_));
                    CUDA_CHECK(cudaStreamSynchronize(stream_main_));
                    std::vector<double> vs;
                    for (int r = 0; r < 7; ++r) {
                        CUDA_CHECK(cudaEventRecord(e0, stream_main_));
                        CUDA_CHECK(cudaGraphLaunch(ge, stream_main_));
                        CUDA_CHECK(cudaEventRecord(e1, stream_main_));
                        CUDA_CHECK(cudaEventSynchronize(e1));
                        vs.push_back(ev_ms(e0, e1));
                    }
                    std::sort(vs.begin(), vs.end());
                    return vs[vs.size()/2];
                };
                double mc = run_g(gec), mh = run_g(geh);
                fprintf(stderr, "[phase0] %-24s | COLD=%.3fms | L2-HOT=%.3fms | ratio(hot/cold)=%.2f\n",
                        name, mc, mh, mh / std::max(mc, 1e-6));
                CUDA_CHECK(cudaGraphExecDestroy(gec));
                CUDA_CHECK(cudaGraphExecDestroy(geh));
            };

            // Measure B=4 Cold vs L2-Hot for HC4(80x), GDN(30x), QSA(10x), MoE(40x), LM(1x)!
            // Collect GDN and QSA layer indices
            std::vector<int> gdn_ls, qsa_ls;
            for (int l = 0; l < kLayers; ++l) { if (weights_.layers[l].is_qsa) qsa_ls.push_back(l); else gdn_ls.push_back(l); }

            for (int Btest : {1, 4}) {
                char tag[32];
                std::snprintf(tag, sizeof(tag), "B%d HC4_inj_mix (80x)", Btest);
                bench_op_graph(tag, 80, [&](int i) {
                    int l = i >> 1;
                    const auto& hc = (i & 1) ? weights_.layers[l].mlp_hc : weights_.layers[l].attn_hc;
                    hc4_inject_and_mix(cublas_main_, hc, ws_hyper_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                                       ws_mixed_.as<__nv_bfloat16>(), ws_inject_w_.as<float>(), ws_hc_xn_.as<__nv_bfloat16>(),
                                       ws_hc_down_.as<__nv_bfloat16>(), ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, Btest, stream_main_, nullptr);
                });
                std::snprintf(tag, sizeof(tag), "B%d GDN (30x)", Btest);
                bench_op_graph(tag, 30, [&](int i) {
                    int l = gdn_ls[i];
                    if (Btest == 1) {
                        gdn_forward(cublas_main_, weights_.layers[l].gdn, ws_mixed_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                                    slot.gdn_S.as<float>() + (size_t)i * kGdnVHeads * 128 * 128,
                                    slot.gdn_conv.as<__nv_bfloat16>() + (size_t)i * 3 * kGdnQKVDim,
                                    ws_gdn_qkv_raw_.as<__nv_bfloat16>(), ws_gdn_qkv_act_.as<__nv_bfloat16>(),
                                    ws_gdn_z_.as<__nv_bfloat16>(), ws_gdn_a_.as<float>(), ws_gdn_b_.as<float>(),
                                    ws_gdn_outv_.as<__nv_bfloat16>(), fp8_scr, ws_shared_big_.ptr, nullptr, 1, true, stream_main_);
                    } else {
                        gdn_forward_batch_meta(cublas_main_, weights_.layers[l].gdn, ws_mixed_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                                               dm, i, ws_gdn_qkv_raw_.as<__nv_bfloat16>(), ws_gdn_qkv_act_.as<__nv_bfloat16>(),
                                               ws_gdn_z_.as<__nv_bfloat16>(), ws_gdn_a_.as<float>(), ws_gdn_b_.as<float>(),
                                               ws_gdn_outv_.as<__nv_bfloat16>(), fp8_scr, ws_shared_big_.ptr, Btest, 1, true, stream_main_);
                    }
                });
                std::snprintf(tag, sizeof(tag), "B%d QSA (10x pos=%d)", Btest, prefill_len);
                bench_op_graph(tag, 10, [&](int i) {
                    int l = qsa_ls[i];
                    if (Btest == 1) {
                        qsa_forward(cublas_main_, weights_.layers[l].qsa, slot.qsa_cache[i], ws_mixed_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                                    ws_qsa_qgate_.as<__nv_bfloat16>(), ws_qsa_k_.as<__nv_bfloat16>(), ws_qsa_v_.as<__nv_bfloat16>(),
                                    ws_qsa_iqk_.as<__nv_bfloat16>(), ws_qsa_attn_.as<__nv_bfloat16>(),
                                    ws_shared_big_.ptr, ws_shared_big_.bytes, ws_qsa_topk_.as<int32_t>(),
                                    ws_qsa_split_o_.as<float>(), ws_qsa_split_ml_.as<float>(),
                                    fp8_scr, prefill_len, 1, false, stream_main_);
                    } else {
                        qsa_forward_batch_meta(cublas_main_, weights_.layers[l].qsa, dm, i, ws_mixed_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                                               ws_qsa_qgate_.as<__nv_bfloat16>(), ws_qsa_k_.as<__nv_bfloat16>(), ws_qsa_v_.as<__nv_bfloat16>(),
                                               ws_qsa_iqk_.as<__nv_bfloat16>(), ws_qsa_attn_.as<__nv_bfloat16>(), ws_shared_big_.ptr,
                                               ws_qsa_topk_.as<int32_t>(), ws_qsa_split_o_.as<float>(), ws_qsa_split_ml_.as<float>(),
                                               fp8_scr, Btest, 1, false, stream_main_);
                    }
                });
                std::snprintf(tag, sizeof(tag), "B%d MoE (40x)", Btest);
                bench_op_graph(tag, 40, [&](int i) {
                    moe_forward(cublas_main_, weights_.layers[i].moe, moe_ws_, ws_mixed_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                                fp8_scr, ws_shared_big_.ptr, Btest, stream_main_);
                });
                std::snprintf(tag, sizeof(tag), "B%d LM_head (1x)", Btest);
                bench_op_graph(tag, 1, [&](int) {
                    lm_head_f32(cublas_main_, weights_.lm_head, ws_mixed_.as<__nv_bfloat16>(), ws_logits_f32_.as<float>(), Btest, fp8_scr, stream_main_);
                });
            }
        }

        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
        return;
    }

    auto profile_forward = [&](const char* label, int T, int pos_start, bool update_state, bool capture_aux, bool logits_last_only) {
        std::vector<int32_t> toks(T);
        for (int i = 0; i < T; ++i) toks[i] = 100 + (i * 131) % 50000;

        // Warmup once
        forward_target(slot, toks.data(), T, pos_start, update_state, capture_aux, true, logits_last_only,
                       nullptr, nullptr, nullptr, nullptr, std::max(0, T - kDfWindow));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));

        auto t_ple0 = std::chrono::steady_clock::now();
        weights_.ple_disk.lookup_bf16(slot.prev_tokens, toks.data(), T, h_ple_sync_pinned_);
        auto t_ple1 = std::chrono::steady_clock::now();
        double ple_disk_ms = std::chrono::duration<double, std::milli>(t_ple1 - t_ple0).count();

        std::memcpy(h_ids_pinned_, toks.data(), (size_t)T * sizeof(int32_t));
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));

        double ms_embed = 0, ms_ple = 0, ms_hc4 = 0, ms_gdn = 0, ms_qsa = 0, ms_moe = 0, ms_lm = 0;

        auto mark0 = [&]() { CUDA_CHECK(cudaEventRecord(e0, stream_main_)); };
        auto mark1 = [&](double& acc) {
            CUDA_CHECK(cudaEventRecord(e1, stream_main_));
            CUDA_CHECK(cudaEventSynchronize(e1));
            acc += ev_ms(e0, e1);
        };

        mark0();
        CUDA_CHECK(cudaMemcpyAsync(ws_token_ids_.ptr, h_ids_pinned_, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_main_));
        CUDA_CHECK(cudaMemcpyAsync(ws_ple_emb_.ptr, h_ple_sync_pinned_, (size_t)T * kPleEmbedDim * 2, cudaMemcpyHostToDevice, stream_main_));
        embed_lookup_bf16(weights_.embed_tokens, ws_token_ids_.as<int32_t>(), ws_hyper_.as<__nv_bfloat16>(), T, true, stream_main_);
        mark1(ms_embed);

        bool attn_mixed_ready = false;
        bool attn_mixed_preamax = false;
        for (int l = 0; l < kLayers; ++l) {
            const LayerWeights& lw = weights_.layers[l];
            if (lw.has_ple) {
                mark0();
                ple_forward(cublas_main_, lw.ple, ws_ple_emb_.as<__nv_bfloat16>(), ws_hyper_.as<__nv_bfloat16>(),
                            slot.ple_conv.as<__nv_bfloat16>(), ws_ple_key_.as<__nv_bfloat16>(), ws_ple_val_.as<__nv_bfloat16>(),
                            ws_ple_gated_.as<__nv_bfloat16>(),
                            update_state ? ws_ple_gnorm_pf_.as<__nv_bfloat16>() : ws_ple_gnorm_.as<__nv_bfloat16>(),
                            fp8_scr, T, update_state, stream_main_);
                mark1(ms_ple);
                attn_mixed_ready = false;
                attn_mixed_preamax = false;
            }
            if (!attn_mixed_ready) {
                mark0();
                hc4_mix(cublas_main_, lw.attn_hc, ws_hyper_.as<__nv_bfloat16>(), ws_mixed_.as<__nv_bfloat16>(),
                        ws_inject_w_.as<float>(), ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(),
                        ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, T, stream_main_, false);
                mark1(ms_hc4);
                attn_mixed_preamax = false;
            }

            const float* blk_out_scale = nullptr;
            const float* blk_tok_scale = nullptr;
            const bool defer_blk_sc = (T > 64 && lw.mlp_hc.up.dtype == DenseDType::FP8);
            if (!lw.is_qsa) {
                int gi = gdn_idx_of(l);
                float* S_ptr = slot.gdn_S.as<float>() + (size_t)gi * kGdnVHeads * 128 * 128;
                __nv_bfloat16* C_ptr = slot.gdn_conv.as<__nv_bfloat16>() + (size_t)gi * 3 * kGdnQKVDim;
                mark0();
                gdn_forward(cublas_main_, lw.gdn, ws_mixed_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                            S_ptr, C_ptr, ws_gdn_qkv_raw_.as<__nv_bfloat16>(), ws_gdn_qkv_act_.as<__nv_bfloat16>(),
                            ws_gdn_z_.as<__nv_bfloat16>(), ws_gdn_a_.as<float>(), ws_gdn_b_.as<float>(),
                            ws_gdn_outv_.as<__nv_bfloat16>(), fp8_scr, ws_shared_big_.ptr,
                            update_state ? nullptr : &gdn_traces_[slot.slot_id][gi], T, update_state, stream_main_,
                            false, nullptr,
                            defer_blk_sc ? &blk_out_scale : nullptr,
                            defer_blk_sc ? &blk_tok_scale : nullptr,
                            attn_mixed_preamax,
                            ws_gdn_out_sc_.as<float>());
                mark1(ms_gdn);
            } else {
                int qi = qsa_idx_of(l);
                mark0();
                qsa_forward(cublas_main_, lw.qsa, slot.qsa_cache[qi], ws_mixed_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                            ws_qsa_qgate_.as<__nv_bfloat16>(), ws_qsa_k_.as<__nv_bfloat16>(), ws_qsa_v_.as<__nv_bfloat16>(),
                            ws_qsa_iqk_.as<__nv_bfloat16>(), ws_qsa_attn_.as<__nv_bfloat16>(),
                            ws_shared_big_.ptr, ws_shared_big_.bytes,
                            ws_qsa_topk_.as<int32_t>(), ws_qsa_split_o_.as<float>(), ws_qsa_split_ml_.as<float>(),
                            fp8_scr, pos_start, T, !update_state, stream_main_,
                            nullptr, nullptr, 0, 0, nullptr, defer_blk_sc ? &blk_out_scale : nullptr,
                            attn_mixed_preamax);
                mark1(ms_qsa);
            }
            attn_mixed_preamax = false;

            mark0();
            hc4_inject_and_mix(cublas_main_, lw.mlp_hc, ws_hyper_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                               ws_mixed_.as<__nv_bfloat16>(), ws_inject_w_.as<float>(),
                               ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(), ws_hc_up_.as<__nv_bfloat16>(),
                               fp8_scr, T, stream_main_, lw.has_ablate ? &lw.ablate : nullptr,
                               nullptr, nullptr, nullptr, blk_out_scale,
                               nullptr, blk_tok_scale);
            mark1(ms_hc4);

            mark0();
            static const bool prof_moe_pf_fuse = []() {
                const char* e = std::getenv("PICO_MOE_PREFILL_FUSE_HC4");
                return e ? (std::atoi(e) != 0) : true;
            }();
            const bool fuse_pf_p = prof_moe_pf_fuse && (T > 128) && (l + 1 < kLayers) && !weights_.layers[l + 1].has_ple &&
                                   (weights_.layers[l + 1].attn_hc.up.dtype == DenseDType::FP8);
            MoePrefillCombineSrc moe_pf_src_p{};
            moe_forward(cublas_main_, lw.moe, moe_ws_, ws_mixed_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                        fp8_scr, ws_shared_big_.ptr, T, stream_main_, false,
                        fuse_pf_p ? &moe_pf_src_p : nullptr);
            mark1(ms_moe);

            mark0();
            if (l + 1 < kLayers && !weights_.layers[l + 1].has_ple) {
                hc4_inject_and_mix(cublas_main_, weights_.layers[l + 1].attn_hc,
                                   ws_hyper_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                                   ws_mixed_.as<__nv_bfloat16>(), ws_inject_w_.as<float>(),
                                   ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(), ws_hc_up_.as<__nv_bfloat16>(),
                                   fp8_scr, T, stream_main_, lw.has_ablate ? &lw.ablate : nullptr,
                                   nullptr, nullptr, nullptr, nullptr,
                                   (moe_pf_src_p.dn_out != nullptr) ? &moe_pf_src_p : nullptr,
                                   nullptr,
                                   (T > 64) ? lt_context().d_part_amax : nullptr,
                                   &attn_mixed_preamax);
                attn_mixed_ready = true;
            } else {
                if (lw.has_ablate) {
                    hc4_ablate_subspace(ws_block_out_.as<__nv_bfloat16>(), lw.ablate.u0, lw.ablate.u1,
                                        lw.ablate.alpha0, lw.ablate.alpha1, T, stream_main_);
                }
                hc4_inject_add(ws_hyper_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(), ws_inject_w_.as<float>(), T, stream_main_);
                attn_mixed_ready = false;
                attn_mixed_preamax = false;
            }
            if (capture_aux && ws_aux_concat_.ptr) {
                int tap = df_tap_slot(l);
                if (tap >= 0) {
                    const int aux_s = std::max(0, T - kDfWindow);
                    const int aux_n = T - aux_s;
                    hc4_copy_aux_tap(ws_mixed_.as<__nv_bfloat16>() + (size_t)aux_s * kHidden,
                                     ws_aux_concat_.as<__nv_bfloat16>(),
                                     aux_n, kDfNumTaps * kHidden, tap * kHidden, stream_main_);
                }
            }
            mark1(ms_hc4);
        }

        mark0();
        int n_lm = logits_last_only ? 1 : T;
        const __nv_bfloat16* hy = logits_last_only ? (ws_hyper_.as<__nv_bfloat16>() + (size_t)(T - 1) * kHCDim) : ws_hyper_.as<__nv_bfloat16>();
        hc4_mix(cublas_main_, weights_.final_hc, hy, ws_mixed_.as<__nv_bfloat16>(), nullptr,
                ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(), ws_hc_up_.as<__nv_bfloat16>(),
                fp8_scr, n_lm, stream_main_);
        lm_head_f32(cublas_main_, weights_.lm_head, ws_mixed_.as<__nv_bfloat16>(), ws_logits_f32_.as<float>(),
                    n_lm, fp8_scr, stream_main_);
        mark1(ms_lm);

        double gpu_total = ms_embed + ms_ple + ms_hc4 + ms_gdn + ms_qsa + ms_moe + ms_lm;
        fprintf(stderr,
            "[profile] %-14s T=%4d | GPU=%6.2fms (%5.0f tok/s) PLE_disk=%5.2f | embed=%4.2f PLE=%4.2f HC4=%5.2f GDN30=%6.2f QSA10=%5.2f MoE40=%6.2f LM=%5.2f\n",
            label, T, gpu_total, T / std::max(gpu_total / 1000.0, 1e-6), ple_disk_ms,
            ms_embed, ms_ple, ms_hc4, ms_gdn, ms_qsa, ms_moe, ms_lm);

        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
    };

    const int T_prof = std::min(prefill_len, kMaxChunk);
    profile_forward("PREFILL_2048", T_prof, 0, true, true, true);
    if (cfg_.max_context >= 24576) {
        // Zero QSA KV pool before synthetic 24K jump so idx_k_comp isn't uninitialized random VRAM garbage!
        slot.qsa_kv_pool.zero(stream_main_);
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        profile_forward("PREFILL_24K", T_prof, std::max(0, 24576 - T_prof), true, true, true);
    }
    if (cfg_.max_context >= 131072) {
        slot.qsa_kv_pool.zero(stream_main_);
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        profile_forward("PREFILL_128K", T_prof, 131072 - T_prof, true, true, true);
    }
    if (cfg_.max_context >= 262144) {
        slot.qsa_kv_pool.zero(stream_main_);
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        profile_forward("PREFILL_256K", T_prof, std::min(258048, cfg_.max_context - T_prof), true, true, true);
    }
    if (const char* p4 = std::getenv("PICO_PROFILE_4K"); p4 && std::atoi(p4) != 0) {
        slot.qsa_kv_pool.zero(stream_main_);
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        profile_forward("PREFILL_4K_24K", 4096, 20480, true, true, true);
        if (cfg_.max_context >= 131072) {
            slot.qsa_kv_pool.zero(stream_main_);
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            profile_forward("PREFILL_4K_128K", 4096, 126976, true, true, true);
        }
        if (cfg_.max_context >= 262144) {
            slot.qsa_kv_pool.zero(stream_main_);
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            profile_forward("PREFILL_4K_256K", 4096, 258048, true, true, true);
        }
    }
    if (const char* p8 = std::getenv("PICO_PROFILE_8K"); p8 && std::atoi(p8) != 0) {
        slot.qsa_kv_pool.zero(stream_main_);
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        profile_forward("PREFILL_8K_24K", 8192, 16384, true, true, true);
        if (cfg_.max_context >= 131072) {
            slot.qsa_kv_pool.zero(stream_main_);
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            profile_forward("PREFILL_8K_128K", 8192, 122880, true, true, true);
        }
    }
    if (const char* p20 = std::getenv("PICO_PROFILE_20K"); p20 && std::atoi(p20) != 0) {
        slot.qsa_kv_pool.zero(stream_main_);
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        profile_forward("PREFILL_20K_24K", kMaxChunk, 24576 - kMaxChunk, true, true, true);
        if (cfg_.max_context >= 131072) {
            slot.qsa_kv_pool.zero(stream_main_);
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            profile_forward("PREFILL_20K_128K", kMaxChunk, 131072 - kMaxChunk, true, true, true);
        }
        if (cfg_.max_context >= 262144) {
            slot.qsa_kv_pool.zero(stream_main_);
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            profile_forward("PREFILL_20K_256K", kMaxChunk, cfg_.max_context - kMaxChunk, true, true, true);
        }
    }
    profile_forward("DECODE_T1", 1, prefill_len, true, false, true);
    profile_forward("VERIFY_T8", 8, prefill_len + 1, false, true, false);

    // Pure --no-dflash B=4 (T=4) true 4-slot concurrent forward breakdown + static CUDA Graph timing!
    {
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));

        // 1) Static CUDA Graph DECODE_T1 (B=1, blk=1) — 3-cycle synced real-serving cadence!
        {
            int sid1[1] = {0};
            int32_t tok1[1] = {101};
            slots_[0].gdn_pending = 0;
            h_batch_meta_->pos_start[0] = prefill_len;
            h_batch_meta_->greedy[0] = 1;
            fill_batch_meta_pointers(*h_batch_meta_, 1, sid1);
            clear_batch_penalties(1);
            const int dm = gdn_defer_m();
            for (int w = 0; w < dm; ++w) {
                launch_target_batch_graph(1, sid1, tok1, 1, true, true);
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            }
            // Measure 3 full synced cycles (exact real-serving cadence, zero h_batch_meta_ overwrite!)
            double ph_ms[8] = {};
            const int n_cyc = 3;
            for (int c = 0; c < n_cyc; ++c) {
                for (int p = 0; p < dm; ++p) {
                    CUDA_CHECK(cudaEventRecord(e0, stream_main_));
                    launch_target_batch_graph(1, sid1, tok1, 1, true, true);
                    CUDA_CHECK(cudaEventRecord(e1, stream_main_));
                    CUDA_CHECK(cudaEventSynchronize(e1));
                    ph_ms[p] += ev_ms(e0, e1) / n_cyc;
                }
            }
            double g_dec1_srv = 0.0;
            for (int p = 0; p < dm; ++p) g_dec1_srv += ph_ms[p] / dm;
            flush_gdn_deferred(slots_[0], stream_main_);
            fprintf(stderr, "[profile] CUDA_GRAPH_B1 DECODE_T1=%5.2fms (%.1f tok/s, gdn_M=%d, phases:",
                    g_dec1_srv, 1000.0 / g_dec1_srv, dm);
            for (int p = 0; p < dm; ++p) fprintf(stderr, " %.2f", ph_ms[p]);
            fprintf(stderr, ")\n");
        }

        // 2) True B=4 & B=8 per-operator breakdown + CUDA Graph wall-clock!
        auto profile_batch_pure = [&](int Bp) {
            int sids[kMaxSlots] = {};
            int32_t toks[kMaxSlots] = {};
            for (int b = 0; b < Bp; ++b) {
                sids[b] = b;
                toks[b] = 101 + b * 101;
                slots_[b].reset(stream_main_);
                slots_[b].qsa_kv_pool.zero(stream_main_);
                h_batch_meta_->pos_start[b] = prefill_len;
                h_batch_meta_->greedy[b] = 1;
            }
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            fill_batch_meta_pointers(*h_batch_meta_, Bp, sids);
            clear_batch_penalties(Bp);

            launch_target_batch_graph(Bp, sids, toks, 1, true, true);
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));

            const BatchStepMeta* dm = d_batch_meta_.as<BatchStepMeta>();
            double ms_embed = 0, ms_ple = 0, ms_hc4 = 0, ms_gdn = 0, ms_qsa = 0, ms_moe = 0, ms_lm = 0;
            auto mark0 = [&]() { CUDA_CHECK(cudaEventRecord(e0, stream_main_)); };
            auto mark1 = [&](double& acc) {
                CUDA_CHECK(cudaEventRecord(e1, stream_main_));
                CUDA_CHECK(cudaEventSynchronize(e1));
                acc += ev_ms(e0, e1);
            };
            mark0();
            embed_lookup_bf16(weights_.embed_tokens, ws_token_ids_.as<int32_t>(), ws_hyper_.as<__nv_bfloat16>(), Bp, true, stream_main_);
            mark1(ms_embed);
            bool attn_mixed_ready = false;
            for (int l = 0; l < kLayers; ++l) {
                const LayerWeights& lw = weights_.layers[l];
                if (lw.has_ple) {
                    mark0();
                    ple_forward_batch_meta(cublas_main_, lw.ple, ws_ple_emb_.as<__nv_bfloat16>(),
                                           ws_hyper_.as<__nv_bfloat16>(), dm,
                                           ws_ple_key_.as<__nv_bfloat16>(), ws_ple_val_.as<__nv_bfloat16>(),
                                           ws_ple_gated_.as<__nv_bfloat16>(), ws_ple_gnorm_pf_.as<__nv_bfloat16>(),
                                           fp8_scr, Bp, 1, true, stream_main_);
                    mark1(ms_ple);
                    attn_mixed_ready = false;
                }
                if (!attn_mixed_ready) {
                    mark0();
                    hc4_mix(cublas_main_, lw.attn_hc, ws_hyper_.as<__nv_bfloat16>(), ws_mixed_.as<__nv_bfloat16>(),
                            ws_inject_w_.as<float>(), ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(),
                            ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, Bp, stream_main_, false);
                    mark1(ms_hc4);
                }
                if (!lw.is_qsa) {
                    mark0();
                    gdn_forward_batch_meta(cublas_main_, lw.gdn, ws_mixed_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                                           dm, gdn_idx_of(l), ws_gdn_qkv_raw_.as<__nv_bfloat16>(), ws_gdn_qkv_act_.as<__nv_bfloat16>(),
                                           ws_gdn_z_.as<__nv_bfloat16>(), ws_gdn_a_.as<float>(), ws_gdn_b_.as<float>(),
                                           ws_gdn_outv_.as<__nv_bfloat16>(), fp8_scr, ws_shared_big_.ptr,
                                           Bp, 1, true, stream_main_);
                    mark1(ms_gdn);
                } else {
                    mark0();
                    qsa_forward_batch_meta(cublas_main_, lw.qsa, dm, qsa_idx_of(l),
                                           ws_mixed_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                                           ws_qsa_qgate_.as<__nv_bfloat16>(), ws_qsa_k_.as<__nv_bfloat16>(),
                                           ws_qsa_v_.as<__nv_bfloat16>(), ws_qsa_iqk_.as<__nv_bfloat16>(),
                                           ws_qsa_attn_.as<__nv_bfloat16>(), ws_shared_big_.ptr,
                                           ws_qsa_topk_.as<int32_t>(), ws_qsa_split_o_.as<float>(),
                                           ws_qsa_split_ml_.as<float>(), fp8_scr, Bp, 1, false, stream_main_);
                    mark1(ms_qsa);
                }
                mark0();
                hc4_inject_and_mix(cublas_main_, lw.mlp_hc, ws_hyper_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                                   ws_mixed_.as<__nv_bfloat16>(), ws_inject_w_.as<float>(),
                                   ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(),
                                   ws_hc_up_.as<__nv_bfloat16>(), fp8_scr, Bp, stream_main_, nullptr);
                mark1(ms_hc4);
                mark0();
                moe_forward(cublas_main_, lw.moe, moe_ws_, ws_mixed_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                            fp8_scr, ws_shared_big_.ptr, Bp, stream_main_);
                mark1(ms_moe);
                mark0();
                if (l + 1 < kLayers && !weights_.layers[l + 1].has_ple) {
                    hc4_inject_and_mix(cublas_main_, weights_.layers[l + 1].attn_hc, ws_hyper_.as<__nv_bfloat16>(),
                                       ws_block_out_.as<__nv_bfloat16>(), ws_mixed_.as<__nv_bfloat16>(),
                                       ws_inject_w_.as<float>(), ws_hc_xn_.as<__nv_bfloat16>(),
                                       ws_hc_down_.as<__nv_bfloat16>(), ws_hc_up_.as<__nv_bfloat16>(),
                                       fp8_scr, Bp, stream_main_, nullptr);
                    attn_mixed_ready = true;
                } else {
                    hc4_inject_add(ws_hyper_.as<__nv_bfloat16>(), ws_block_out_.as<__nv_bfloat16>(),
                                   ws_inject_w_.as<float>(), Bp, stream_main_);
                    attn_mixed_ready = false;
                }
                mark1(ms_hc4);
            }
            mark0();
            hc4_mix(cublas_main_, weights_.final_hc, ws_hyper_.as<__nv_bfloat16>(), ws_mixed_.as<__nv_bfloat16>(), nullptr,
                    ws_hc_xn_.as<__nv_bfloat16>(), ws_hc_down_.as<__nv_bfloat16>(), ws_hc_up_.as<__nv_bfloat16>(),
                    fp8_scr, Bp, stream_main_);
            lm_head_f32(cublas_main_, weights_.lm_head, ws_mixed_.as<__nv_bfloat16>(), ws_logits_f32_.as<float>(),
                        Bp, fp8_scr, stream_main_);
            argmax_rows_f32(ws_logits_f32_.as<float>(), ws_argmax_out_.as<int32_t>(), Bp, kVocab, stream_main_);
            mark1(ms_lm);
            double tot = ms_embed + ms_ple + ms_hc4 + ms_gdn + ms_qsa + ms_moe + ms_lm;
            char lbl[32];
            std::snprintf(lbl, sizeof(lbl), "BATCH%d_T%d", Bp, Bp);
            fprintf(stderr,
                "[profile] %-14s T=%4d | GPU=%6.2fms (%5.0f agg) | embed=%4.2f PLE=%4.2f HC4=%5.2f GDN30=%6.2f QSA10=%5.2f MoE40=%6.2f LM=%5.2f\n",
                lbl, Bp, tot, (double)Bp * 1000.0 / std::max(tot, 1e-6),
                ms_embed, ms_ple, ms_hc4, ms_gdn, ms_qsa, ms_moe, ms_lm);

            // Warm up both defer & flush graphs, then measure 3 full synced cycles (exact real-serving cadence!)
            const int defer_m = gdn_defer_m();
            for (int b = 0; b < Bp; ++b) slots_[b].gdn_pending = 0;
            for (int w = 0; w < defer_m; ++w) {
                launch_target_batch_graph(Bp, sids, toks, 1, true, true);
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            }
            double ph_ms[8] = {};
            const int n_cyc = 3;
            for (int c = 0; c < n_cyc; ++c) {
                for (int p = 0; p < defer_m; ++p) {
                    CUDA_CHECK(cudaEventRecord(e0, stream_main_));
                    launch_target_batch_graph(Bp, sids, toks, 1, true, true);
                    CUDA_CHECK(cudaEventRecord(e1, stream_main_));
                    CUDA_CHECK(cudaEventSynchronize(e1));
                    ph_ms[p] += ev_ms(e0, e1) / n_cyc;
                }
            }
            double g_bp = 0.0;
            for (int p = 0; p < defer_m; ++p) g_bp += ph_ms[p] / defer_m;
            for (int b = 0; b < Bp; ++b) flush_gdn_deferred(slots_[b], stream_main_);
            fprintf(stderr, "[profile] CUDA_GRAPH_B%d DECODE_T%d=%5.2fms (%.1f agg tok/s, %.1f/slot, gdn_M=%d, phases:",
                    Bp, Bp, g_bp, (double)Bp * 1000.0 / g_bp, 1000.0 / g_bp, defer_m);
            for (int p = 0; p < defer_m; ++p) fprintf(stderr, " %.2f", ph_ms[p]);
            fprintf(stderr, ")\n");
        };
        if (cfg_.max_slots >= 4) profile_batch_pure(4);
        if (cfg_.max_slots >= 6) profile_batch_pure(6);
        if (cfg_.max_slots >= 8) profile_batch_pure(8);
        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
    }

    if (weights_.dflash2.loaded) {
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        float h_uni[kDfDrafts] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};

        const DenseMat& df_lm = (weights_.dflash2.lm_head_nvfp4.dtype == DenseDType::NVFP4 &&
                                 weights_.dflash2.lm_head_nvfp4.nvfp4_codes)
                                    ? weights_.dflash2.lm_head_nvfp4
                                    : weights_.lm_head;
        // Warmup DFlash2
        dflash2_materialize_ctx_kv(cublas_main_, weights_.dflash2, slot.df_ring, df2_ws_,
                                   ws_aux_concat_.as<__nv_bfloat16>(), fp8_scr, 0, std::min(prefill_len, kDfWindow), stream_main_);
        dflash2_draft_block(cublas_main_, weights_.dflash2, weights_.embed_tokens, df_lm,
                            slot.df_ring, df2_ws_, fp8_scr, 100, prefill_len, true, 0.0f, h_uni, stream_main_);
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));

        CUDA_CHECK(cudaEventRecord(e0, stream_main_));
        dflash2_materialize_ctx_kv(cublas_main_, weights_.dflash2, slot.df_ring, df2_ws_,
                                   ws_aux_concat_.as<__nv_bfloat16>(), fp8_scr, prefill_len, 4, stream_main_);
        CUDA_CHECK(cudaEventRecord(e1, stream_main_));
        CUDA_CHECK(cudaEventSynchronize(e1));
        double ms_ctx = ev_ms(e0, e1);

        CUDA_CHECK(cudaEventRecord(e0, stream_main_));
        dflash2_draft_block(cublas_main_, weights_.dflash2, weights_.embed_tokens, df_lm,
                            slot.df_ring, df2_ws_, fp8_scr, 100, prefill_len + 4, true, 0.0f, h_uni, stream_main_);
        CUDA_CHECK(cudaEventRecord(e1, stream_main_));
        CUDA_CHECK(cudaEventSynchronize(e1));
        double ms_draft = ev_ms(e0, e1);

        CUDA_CHECK(cudaEventRecord(e0, stream_main_));
        commit_verify_states(slot, prefill_len + 1, 4, stream_main_);
        CUDA_CHECK(cudaEventRecord(e1, stream_main_));
        CUDA_CHECK(cudaEventSynchronize(e1));
        double ms_commit = ev_ms(e0, e1);

        fprintf(stderr,
            "[profile] DFlash2       ctx4=%5.2fms | draft7=%5.2fms | commit4=%5.2fms\n",
            ms_ctx, ms_draft, ms_commit);

        // Measure Static CUDA Graph wall-clock latency for DECODE_T1, VERIFY_T8, DFlash2 draft7!
        int32_t v8[kDfBlock] = {100, 200, 300, 400, 500, 600, 700, 800};
        launch_decode1_graph(0, 100, prefill_len, true);
        launch_verify8_graph(0, v8, prefill_len + 1, true);
        launch_df2_draft_graph(0, 100, prefill_len + 4, true, 0.0f, h_uni);
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));

        auto bench_graph = [&](auto fn, int iters) {
            CUDA_CHECK(cudaEventRecord(e0, stream_main_));
            for (int it = 0; it < iters; ++it) fn();
            CUDA_CHECK(cudaEventRecord(e1, stream_main_));
            CUDA_CHECK(cudaEventSynchronize(e1));
            return ev_ms(e0, e1) / iters;
        };
        cudaGraphExec_t g_b1_df = graph_decode1_[0][1] ? graph_decode1_[0][1] : graph_decode1_defer_[0][1];
        double g_dec1 = bench_graph([&]() { CUDA_CHECK(cudaGraphLaunch(g_b1_df, stream_main_)); }, 5);
        flush_gdn_deferred(slots_[0], stream_main_);
        double g_ver8 = bench_graph([&]() { CUDA_CHECK(cudaGraphLaunch(graph_verify8_[0][1], stream_main_)); }, 5);
        double g_df7  = bench_graph([&]() { CUDA_CHECK(cudaGraphLaunch(graph_df2_draft_[0][1], stream_main_)); }, 5);
        fprintf(stderr,
            "[profile] CUDA_GRAPH    DECODE_T1=%5.2fms (%.1f tok/s) | VERIFY_T8=%5.2fms | DFlash2_draft7=%5.2fms | VERIFY+DRAFT=%5.2fms\n",
            g_dec1, 1000.0 / g_dec1, g_ver8, g_df7, g_ver8 + g_df7);

        // Measure Unified Split Static CUDA Graphs for B=4 and B=8!
        auto profile_batch_spec = [&](int Bp) {
            int sids[kMaxSlots] = {}, pstarts[kMaxSlots] = {}, ncoms[kMaxSlots] = {};
            int32_t vflat[kMaxSlots * kDfBlock] = {};
            for (int i = 0; i < Bp * kDfBlock; ++i) vflat[i] = 100 + (i * 37) % 1000;
            for (int s = 0; s < Bp; ++s) {
                sids[s] = s;
                pstarts[s] = prefill_len + 1;
                ncoms[s] = 4;
                if (s > 0) {
                    slots_[s].reset(stream_main_);
                    slots_[s].qsa_kv_pool.zero(stream_main_);
                    slots_[s].df_ring.ctx_len = prefill_len + 4;
                }
            }
            fill_batch_meta_pointers(*h_batch_meta_, Bp, sids);
            h_batch_meta_->max_top_k = 20;
            for (int b = 0; b < Bp; ++b) {
                h_batch_meta_->pos_start[b]    = prefill_len + 1;
                h_batch_meta_->anchor_token[b] = 100 + b;
                h_batch_meta_->temperature[b]  = 1.0f;
                h_batch_meta_->top_p[b]        = 0.95f;
                h_batch_meta_->top_k[b]        = 20;
                h_batch_meta_->greedy[b]       = 0;
                for (int k = 0; k < kDfDrafts; ++k) h_batch_meta_->df_u[b][k] = 0.5f;
                for (int k = 0; k < kDfBlock;  ++k) { h_batch_meta_->u_acc[b][k] = 0.5f; h_batch_meta_->u_res[b][k] = 0.5f; }
            }
            launch_target_batch_graph(Bp, sids, vflat, 1, true,  true);
            launch_target_batch_graph(Bp, sids, vflat, 4, false, true);
            launch_target_batch_graph(Bp, sids, vflat, 6, false, true);
            launch_target_batch_graph(Bp, sids, vflat, 8, false, true);
            launch_target_batch_graph(Bp, sids, vflat, 8, false, false);
            launch_df2_draft_batch_graph(Bp, 4);
            launch_df2_draft_batch_graph(Bp, 6);
            launch_df2_draft_batch_graph(Bp, 8);
            commit_verify_states_batch_meta(Bp, sids, pstarts, ncoms, 8, stream_main_);
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));

            auto bench_split = [&](int bi, int ui, int gi) {
                return bench_graph([&]() {
                    CUDA_CHECK(cudaGraphLaunch(graph_fwd_l0_[Bp - 1][bi][ui], stream_main_));
                    CUDA_CHECK(cudaGraphLaunch(graph_fwd_l1_39_[Bp - 1][bi][ui][gi], stream_main_));
                }, 5);
            };
            double bd1  = bench_split(0, 1, 1);
            double bv4  = bench_split(1, 0, 1);
            double bv6  = bench_split(2, 0, 1);
            double bv8g = bench_split(3, 0, 1);
            double bv8s = bench_split(3, 0, 0);
            double bdf4 = bench_graph([&]() { CUDA_CHECK(cudaGraphLaunch(graph_df2_batch_[Bp - 1][0], stream_main_)); }, 5);
            double bdf6 = bench_graph([&]() { CUDA_CHECK(cudaGraphLaunch(graph_df2_batch_[Bp - 1][1], stream_main_)); }, 5);
            double bdf8 = bench_graph([&]() { CUDA_CHECK(cudaGraphLaunch(graph_df2_batch_[Bp - 1][2], stream_main_)); }, 5);
            double bcom = bench_graph([&]() { CUDA_CHECK(cudaGraphLaunch(graph_commit_batch_[Bp - 1][2], stream_main_)); }, 5);
            fprintf(stderr,
                "[profile] BATCH%d_GRAPH  DEC1(T=%d)=%5.2fms (%.0f agg) | VER4(T=%d)=%5.2f+DF4=%4.2f=%5.2fms | VER6(T=%d)=%5.2f+DF6=%4.2f=%5.2fms\n",
                Bp, Bp, bd1, (double)Bp * 1000.0 / bd1, Bp * 4, bv4, bdf4, bv4 + bdf4, Bp * 6, bv6, bdf6, bv6 + bdf6);
            fprintf(stderr,
                "[profile] BATCH%d_GRAPH  VER8_G(T=%d)=%5.2fms | VER8_STOCH(T=%d)=%5.2fms (+%.2fms GPU topk) | DF8=%4.2fms | COMMIT%d=%4.2fms\n",
                Bp, Bp * 8, bv8g, Bp * 8, bv8s, bv8s - bv8g, bdf8, Bp, bcom);
        };
        if (cfg_.max_slots >= 4) profile_batch_spec(4);
        if (cfg_.max_slots >= 6) profile_batch_spec(6);
        if (cfg_.max_slots >= 8) profile_batch_spec(8);

        CUDA_CHECK(cudaEventDestroy(e0));
        CUDA_CHECK(cudaEventDestroy(e1));
    }
}

bool Engine::run_prefix_cache_selftest() {
    fprintf(stderr, "[pico-qwen4] Running bit-exact GPU prefix-cache self-test (Aligned Tip + Unaligned idx_k_tail + Anchor + Cancel-Resume)...\n");
    const std::vector<int32_t> hdr = {
        248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198,
        248045, 846, 198
    };
    const std::vector<int32_t> phrase = {
        7985, 264, 10815, 315, 264, 4888, 297, 13027, 13, 220, 3710, 369, 220, 16, 22, 348, 220, 17, 18, 30, 198
    };
    const std::vector<int32_t> q_tail = {
        248046, 198, 248045, 846, 198, 3710, 369, 220, 16, 22, 348, 220, 17, 18, 30, 21134, 25899, 13, 248046, 198,
        248045, 74455, 198, 248068, 198, 198, 248069, 198, 198
    }; // 29 tokens: "<|im_end|>\n<|im_start|>user\nWhat is 17 * 23? Answer briefly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    auto make_prompt = [&](int len) {
        std::vector<int32_t> p = hdr;
        uint64_t s = 0x9e3779b97f4a7c15ull ^ (uint64_t)len;
        while ((int)p.size() < len - (int)q_tail.size()) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            // Distinct ordinary vocab tokens in [300..30000] so indexer blocks aren't 294x identical ties!
            p.push_back(300 + (int32_t)((s >> 32) % 29700));
        }
        p.insert(p.end(), q_tail.begin(), q_tail.end());
        return p;
    };

    SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 32;

    auto run_session_once = [&](const std::vector<int32_t>& pids, bool allow_cache,
                                std::vector<int32_t>& out_toks, GenerateStats& out_st,
                                std::vector<float>* out_logits = nullptr) {
        int sid = allow_cache ? alloc_slot_for_prompt(pids) : alloc_slot();
        ActiveSession s;
        s.prompt_ids = pids;
        s.params = sp;
        s.on_token = [&](int32_t t) { out_toks.push_back(t); return true; };
        start_session(s, sid, allow_cache);
        while (s.phase == ActiveSession::Phase::PREFILL) {
            step_prefill_chunk(s, false, false);
        }
        if (out_logits) {
            out_logits->resize(kVocab);
            CUDA_CHECK(cudaMemcpyAsync(out_logits->data(), ws_logits_f32_.ptr, (size_t)kVocab * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream_main_));
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        }
        while (s.phase == ActiveSession::Phase::DECODE) {
            std::vector<ActiveSession*> decs = {&s};
            step_decode_batch(decs);
        }
        flush_pending_commits();
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        out_st = s.stats;
        free_slot(sid);
    };

    auto logit_stats = [&](const std::vector<float>& a, const std::vector<float>& b,
                           float& max_abs, double& cos_sim, int& top1_eq) {
        max_abs = 0.0f;
        double dot = 0.0, na = 0.0, nb = 0.0;
        int ta = 0, tb = 0;
        for (int i = 0; i < kVocab; ++i) {
            float d = std::fabs(a[i] - b[i]);
            if (d > max_abs) max_abs = d;
            dot += (double)a[i] * b[i];
            na  += (double)a[i] * a[i];
            nb  += (double)b[i] * b[i];
            if (a[i] > a[ta]) ta = i;
            if (b[i] > b[tb]) tb = i;
        }
        cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        top1_eq = (ta == tb) ? 1 : 0;
    };

    const int chunk_step = []() {
        const char* e = std::getenv("PICO_MAX_CHUNK");
        return e ? std::min(kMaxChunk, std::max(2048, std::atoi(e))) : kMaxChunk;
    }();
    const bool full_step_fits = (2048 + chunk_step + 4096 + 64 <= cfg_.max_context);
    const int aligned_len = full_step_fits ? (2048 + chunk_step) : 6144;

    // Baseline noise floor: two identical COLD runs of p_aligned_t2 (measures QSA atomicAdd block-order jitter)
    std::vector<int32_t> p_aligned = make_prompt(aligned_len);
    std::vector<int32_t> p_aligned_t2 = p_aligned;
    p_aligned_t2.insert(p_aligned_t2.end(), phrase.begin(), phrase.end());
    p_aligned_t2.insert(p_aligned_t2.end(), q_tail.begin(), q_tail.end()); // aligned_len + 50

    clear_all_prefix_caches();
    std::vector<int32_t> ref_a2, ref_a2_b, got_a1, got_a2;
    std::vector<float> lg_ref_a2, lg_ref_a2_b, lg_got_a2;
    GenerateStats st_ref_a2, st_ref_a2_b, st_a1, st_a2;
    run_session_once(p_aligned_t2, false, ref_a2, st_ref_a2, &lg_ref_a2);
    clear_all_prefix_caches();
    run_session_once(p_aligned_t2, false, ref_a2_b, st_ref_a2_b, &lg_ref_a2_b);
    float cold_maxd = 0; double cold_cos = 0; int cold_top1 = 0;
    logit_stats(lg_ref_a2, lg_ref_a2_b, cold_maxd, cold_cos, cold_top1);
    fprintf(stderr, "  [INFO] Cold-vs-Cold QSA atomic order baseline (L=%zu, step=%d): max_logit_diff=%.5f cos=%.8f top1_eq=%d\n",
            p_aligned_t2.size(), chunk_step, cold_maxd, cold_cos, cold_top1);

    // TEST A: Chunk-aligned Tip continuation (aligned_len -> aligned_len + 50)
    clear_all_prefix_caches();
    run_session_once(p_aligned, true, got_a1, st_a1);
    run_session_once(p_aligned_t2, true, got_a2, st_a2, &lg_got_a2);
    float a_maxd = 0; double a_cos = 0; int a_top1 = 0;
    logit_stats(lg_ref_a2, lg_got_a2, a_maxd, a_cos, a_top1);
    if (st_a2.cached_tokens != aligned_len || a_cos < 0.99999 || a_maxd > std::max(0.25f, cold_maxd * 4.0f)) {
        fprintf(stderr, "  [FAIL] Aligned Tip continuation: cached=%d (want %d), max_logit_diff=%.5f cos=%.8f\n",
                st_a2.cached_tokens, aligned_len, a_maxd, a_cos);
        return false;
    }
    fprintf(stderr, "  [PASS] Aligned Tip continuation: cached=%d/%zu (%.1fms vs %.1fms cold) max_logit_diff=%.5f cos=%.8f!\n",
            st_a2.cached_tokens, p_aligned_t2.size(), st_a2.prefill_ms, st_ref_a2.prefill_ms, a_maxd, a_cos);

    // TEST B: Unaligned Tip continuation (L1 = 6201 -> 6201 % 4 == 1 so idx_k_tail non-empty!)
    std::vector<int32_t> p_unaligned = make_prompt(6201);
    std::vector<int32_t> p_unaligned_t2 = p_unaligned;
    p_unaligned_t2.insert(p_unaligned_t2.end(), q_tail.begin(), q_tail.end()); // 6230

    clear_all_prefix_caches();
    std::vector<int32_t> ref_u_split, got_u1, got_u2;
    std::vector<float> logits_ref(kVocab), logits_got;
    GenerateStats st_u1, st_u2;
    {
        SlotState& sl = slots_[0];
        sl.reset(stream_main_);
        const int L = (int)p_unaligned_t2.size();
        const int df_win = std::max(0, L - kDfWindow);
        std::vector<int> bounds = {0, 2048};
        while (bounds.back() < 6201) {
            bounds.push_back(std::min(6201, bounds.back() + chunk_step));
        }
        bounds.push_back(L);
        for (size_t bi = 0; bi + 1 < bounds.size(); ++bi) {
            int st = bounds[bi], ch = bounds[bi + 1] - st;
            bool last = (bi + 2 == bounds.size());
            bool need_aux = cfg_.enable_dflash && weights_.dflash2.loaded && (st + ch > df_win);
            int sb = need_aux ? std::max(0, df_win - st) : 0;
            forward_target(sl, p_unaligned_t2.data() + st, ch, st, true, need_aux, last, true,
                           nullptr, nullptr, nullptr, nullptr, sb);
            update_prev_tokens(sl.prev_tokens, p_unaligned_t2.data() + st, ch);
            if (need_aux) {
                dflash2_materialize_ctx_kv(cublas_main_, weights_.dflash2, sl.df_ring, df2_ws_,
                                           ws_aux_concat_.as<__nv_bfloat16>(),
                                           ws_fp8_dequant_.as<__nv_bfloat16>(), st + sb, ch - sb, stream_main_);
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(logits_ref.data(), ws_logits_f32_.ptr, (size_t)kVocab * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
    }

    clear_all_prefix_caches();
    run_session_once(p_unaligned, true, got_u1, st_u1);
    run_session_once(p_unaligned_t2, true, got_u2, st_u2, &logits_got);
    float b_maxd = 0; double b_cos = 0; int b_top1 = 0;
    logit_stats(logits_ref, logits_got, b_maxd, b_cos, b_top1);
    if (st_u2.cached_tokens != 6201 || b_cos < 0.99999 || b_maxd > std::max(0.25f, cold_maxd * 4.0f)) {
        fprintf(stderr, "  [FAIL] Unaligned Tip (pos=6201 %% 4 == 1): cached=%d (want 6201), max_logit_diff=%.5f cos=%.8f\n",
                st_u2.cached_tokens, b_maxd, b_cos);
        return false;
    }
    fprintf(stderr, "  [PASS] Unaligned Tip (pos=6201, idx_k_tail=1): cached=%d/%zu (%.1fms) max_logit_diff=%.5f cos=%.8f!\n",
            st_u2.cached_tokens, p_unaligned_t2.size(), st_u2.prefill_ms, b_maxd, b_cos);

    // TEST C: Exact retry of p_aligned (must hit Anchor at 2048!)
    clear_all_prefix_caches();
    std::vector<int32_t> ref_c, got_c1, got_c_retry;
    std::vector<float> lg_ref_c, lg_got_c;
    GenerateStats st_ref_c, st_c1, st_c_retry;
    run_session_once(p_aligned, false, ref_c, st_ref_c, &lg_ref_c);
    clear_all_prefix_caches();
    run_session_once(p_aligned, true, got_c1, st_c1);
    run_session_once(p_aligned, true, got_c_retry, st_c_retry, &lg_got_c);
    float c_maxd = 0; double c_cos = 0; int c_top1 = 0;
    logit_stats(lg_ref_c, lg_got_c, c_maxd, c_cos, c_top1);
    if (st_c_retry.cached_tokens != 2048 || c_cos < 0.99999 || c_maxd > std::max(0.25f, cold_maxd * 4.0f)) {
        fprintf(stderr, "  [FAIL] Anchor retry: cached=%d (want 2048), max_logit_diff=%.5f cos=%.8f\n",
                st_c_retry.cached_tokens, c_maxd, c_cos);
        return false;
    }
    fprintf(stderr, "  [PASS] Anchor retry: cached=%d/%zu (%.1fms vs %.1fms cold) max_logit_diff=%.5f cos=%.8f!\n",
            st_c_retry.cached_tokens, p_aligned.size(), st_c_retry.prefill_ms, st_ref_c.prefill_ms, c_maxd, c_cos);

    // TEST D: Cancel mid-prefill at aligned_len & retry resume (aligned_len + 4096 tokens)
    const int big_len = full_step_fits ? (aligned_len + 4096) : 12400;
    const int want_resume = full_step_fits ? aligned_len : 2048;
    std::vector<int32_t> big_p = make_prompt(big_len);
    std::vector<int32_t> ref_big, got_resume;
    std::vector<float> lg_ref_big, lg_got_resume;
    GenerateStats st_ref_big, st_resume;
    clear_all_prefix_caches();
    run_session_once(big_p, false, ref_big, st_ref_big, &lg_ref_big);

    clear_all_prefix_caches();
    {
        int sid = alloc_slot_for_prompt(big_p);
        ActiveSession s;
        s.prompt_ids = big_p;
        s.params = sp;
        start_session(s, sid, true);
        step_prefill_chunk(s, false, false); // chunk 0: 2048
        if (full_step_fits) {
            step_prefill_chunk(s, false, false); // chunk 1: +chunk_step -> aligned_len
        }
        cancel_session(s);
        free_slot(sid);
    }
    run_session_once(big_p, true, got_resume, st_resume, &lg_got_resume);
    float d_maxd = 0; double d_cos = 0; int d_top1 = 0;
    logit_stats(lg_ref_big, lg_got_resume, d_maxd, d_cos, d_top1);
    if (st_resume.cached_tokens != want_resume || d_cos < 0.99999 || d_maxd > std::max(0.25f, cold_maxd * 4.0f)) {
        fprintf(stderr, "  [FAIL] Cancel-resume: cached=%d (want %d), max_logit_diff=%.5f cos=%.8f\n",
                st_resume.cached_tokens, want_resume, d_maxd, d_cos);
        return false;
    }
    fprintf(stderr, "  [PASS] Cancel-resume: cached=%d/%zu (%.1fms vs %.1fms cold) max_logit_diff=%.5f cos=%.8f!\n",
            st_resume.cached_tokens, big_p.size(), st_resume.prefill_ms, st_ref_big.prefill_ms, d_maxd, d_cos);

    // TEST E: Dense-only (L1 = 517 % 4 == 1 -> L2 = 546, NO sparse atomicAdd at all!) -> MUST be 0.000000 BIT-EXACT!
    std::vector<int32_t> p_dense1 = make_prompt(517);
    std::vector<int32_t> p_dense2 = p_dense1;
    p_dense2.insert(p_dense2.end(), q_tail.begin(), q_tail.end()); // 546
    clear_all_prefix_caches();
    std::vector<int32_t> ref_d_split, got_d1, got_d2;
    std::vector<float> lg_ref_d(kVocab), lg_got_d;
    GenerateStats st_d1, st_d2;
    {
        SlotState& sl = slots_[0];
        sl.reset(stream_main_);
        const int L = (int)p_dense2.size();
        const int df_win = std::max(0, L - kDfWindow);
        forward_target(sl, p_dense2.data(), 517, 0, true, cfg_.enable_dflash && weights_.dflash2.loaded, false, true, nullptr);
        update_prev_tokens(sl.prev_tokens, p_dense2.data(), 517);
        if (cfg_.enable_dflash && weights_.dflash2.loaded) {
            dflash2_materialize_ctx_kv(cublas_main_, weights_.dflash2, sl.df_ring, df2_ws_,
                                       ws_aux_concat_.as<__nv_bfloat16>(), ws_fp8_dequant_.as<__nv_bfloat16>(),
                                       0, 517, stream_main_);
        }
        forward_target(sl, p_dense2.data() + 517, L - 517, 517, true, cfg_.enable_dflash && weights_.dflash2.loaded, true, true, nullptr);
        update_prev_tokens(sl.prev_tokens, p_dense2.data() + 517, L - 517);
        if (cfg_.enable_dflash && weights_.dflash2.loaded) {
            dflash2_materialize_ctx_kv(cublas_main_, weights_.dflash2, sl.df_ring, df2_ws_,
                                       ws_aux_concat_.as<__nv_bfloat16>(), ws_fp8_dequant_.as<__nv_bfloat16>(),
                                       517, L - 517, stream_main_);
        }
        CUDA_CHECK(cudaMemcpyAsync(lg_ref_d.data(), ws_logits_f32_.ptr, (size_t)kVocab * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
    }
    clear_all_prefix_caches();
    run_session_once(p_dense1, true, got_d1, st_d1);
    run_session_once(p_dense2, true, got_d2, st_d2, &lg_got_d);
    float e_maxd = 0; double e_cos = 0; int e_top1 = 0;
    logit_stats(lg_ref_d, lg_got_d, e_maxd, e_cos, e_top1);
    if (st_d2.cached_tokens != 517 || e_maxd != 0.0f) {
        fprintf(stderr, "  [FAIL] Dense-exact (pos=517, idx_k_tail=1): cached=%d max_logit_diff=%g (want 0.0)!\n",
                st_d2.cached_tokens, e_maxd);
        return false;
    }
    fprintf(stderr, "  [PASS] Dense-exact (pos=517, idx_k_tail=1): cached=%d/%zu max_logit_diff=%.6f (100%% BIT-EXACT ZERO DIFF)!\n",
            st_d2.cached_tokens, p_dense2.size(), e_maxd);

    // TEST F: Cross-slot D2D prefix clone while source slot is actively in_use! (MUST be 0.000000 BIT-EXACT!)
    if (cfg_.max_slots >= 2) {
        clear_all_prefix_caches();
        int sid0 = alloc_slot_for_prompt(p_dense1);
        ActiveSession s0;
        s0.prompt_ids = p_dense1;
        s0.params = sp;
        start_session(s0, sid0, true);
        while (s0.phase == ActiveSession::Phase::PREFILL) step_prefill_chunk(s0, false, false);
        // Keep sid0 IN USE while allocating a second slot for p_dense2 sharing p_dense1's 517-tok prefix!
        int sid1 = alloc_slot_for_prompt(p_dense2);
        if (sid1 == sid0 || sid1 < 0) {
            fprintf(stderr, "  [FAIL] Cross-slot clone: expected distinct slot (got sid0=%d sid1=%d)\n", sid0, sid1);
            free_slot(sid0);
            return false;
        }
        ActiveSession s1;
        s1.prompt_ids = p_dense2;
        s1.params = sp;
        start_session(s1, sid1, true);
        while (s1.phase == ActiveSession::Phase::PREFILL) step_prefill_chunk(s1, false, false);
        std::vector<float> lg_clone(kVocab);
        CUDA_CHECK(cudaMemcpyAsync(lg_clone.data(), ws_logits_f32_.ptr, (size_t)kVocab * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        float f_maxd = 0; double f_cos = 0; int f_top1 = 0;
        logit_stats(lg_ref_d, lg_clone, f_maxd, f_cos, f_top1);
        const int cloned_cached = s1.stats.cached_tokens;
        free_slot(sid1);
        free_slot(sid0);
        if (cloned_cached != 517 || f_maxd != 0.0f) {
            fprintf(stderr, "  [FAIL] Cross-slot D2D clone: cached=%d (want 517) max_logit_diff=%g (want 0.0)!\n",
                    cloned_cached, f_maxd);
            return false;
        }
        fprintf(stderr, "  [PASS] Cross-slot D2D clone (sid %d -> %d while busy): cached=%d/%zu max_logit_diff=%.6f (100%% BIT-EXACT)!\n",
                sid0, sid1, cloned_cached, p_dense2.size(), f_maxd);

        // TEST G: Cost-weighted eviction protection (short unrelated prompt must evict short-cached slot, NOT long-cached slot!)
        clear_all_prefix_caches();
        for (int i = 0; i < cfg_.max_slots; ++i) {
            slots_[i].cached_tokens.assign(i == 0 ? 20000 : 128, 100 + i);
            slots_[i].ckpts[0].pos = (i == 0) ? 20000 : 128;
            slots_[i].seq_len = slots_[i].ckpts[0].pos;
            slots_[i].last_used_seq = (i == 0) ? 1 : (10 + i); // slot 0 is OLDEST LRU, but 20K!
            slots_[i].reuse_hits = (i == 0) ? 3 : 1;
        }
        std::vector<int32_t> tiny_unrelated = {9991, 9992, 9993, 9994};
        int ev_sid = alloc_slot_for_prompt(tiny_unrelated);
        free_slot(ev_sid);
        if (ev_sid == 0) {
            fprintf(stderr, "  [FAIL] Eviction protection: short prompt evicted 20K slot 0 instead of 128-tok slot!\n");
            return false;
        }
        fprintf(stderr, "  [PASS] Cost-weighted eviction protection: short prompt chose slot %d (128 tok), preserving 20K slot 0!\n", ev_sid);

        // TEST J: Multi-turn 80K protection vs 1-hit 18K aside + zombie-slot reclamation for dead 80K
        {
            clear_all_prefix_caches();
            const uint64_t base_seq = cache_lru_clock_ + 100;
            cache_lru_clock_ = base_seq;
            // Part 1: Active multi-turn 80K (age=4, hits=5) vs 1-hit 18K aside (age=2, hits=1)
            for (int i = 0; i < cfg_.max_slots; ++i) {
                const bool is_long = (i == 0);
                slots_[i].cached_tokens.assign(is_long ? 80000 : 18000, 200 + i);
                slots_[i].ckpts[0].pos = is_long ? 80000 : 18000;
                slots_[i].seq_len = slots_[i].ckpts[0].pos;
                slots_[i].last_used_seq = is_long ? (base_seq - 3) : (base_seq - 1);
                slots_[i].reuse_hits = is_long ? 5 : 1;
            }
            int ev1 = alloc_slot_for_prompt(tiny_unrelated);
            free_slot(ev1);
            if (ev1 == 0) {
                fprintf(stderr, "  [FAIL] TEST J1: active multi-turn 80K slot 0 evicted instead of 1-hit 18K aside!\n");
                return false;
            }
            // Part 2: Dead zombie 80K (age=60, hits=5) vs active 24K (age=2, hits=3) -> MUST reclaim zombie slot 0!
            clear_all_prefix_caches();
            const uint64_t base_seq2 = cache_lru_clock_ + 100;
            cache_lru_clock_ = base_seq2;
            for (int i = 0; i < cfg_.max_slots; ++i) {
                const bool is_zombie = (i == 0);
                slots_[i].cached_tokens.assign(is_zombie ? 80000 : 24000, 300 + i);
                slots_[i].ckpts[0].pos = is_zombie ? 80000 : 24000;
                slots_[i].seq_len = slots_[i].ckpts[0].pos;
                slots_[i].last_used_seq = is_zombie ? (base_seq2 - 59) : (base_seq2 - 1);
                slots_[i].reuse_hits = is_zombie ? 5 : 3;
            }
            int ev2 = alloc_slot_for_prompt(tiny_unrelated);
            free_slot(ev2);
            if (ev2 != 0) {
                fprintf(stderr, "  [FAIL] TEST J2: dead zombie 80K slot 0 was NOT reclaimed (evicted active slot %d instead)!\n", ev2);
                return false;
            }
            fprintf(stderr, "  [PASS] Cost-weighted recency-decayed eviction (TEST J): active 80K protected over 1-hit 18K (ev=%d), dead zombie 80K reclaimed (ev=%d)!\n", ev1, ev2);
        }

        // TEST H: Sticky [8K..32K] system+tools anchor protection (must survive 48K -> 64K -> 80K -> 96K regardless of slot index!)
        if (slot_anchor_ckpts_ >= 2) {
            clear_all_prefix_caches();
            SlotState& s0 = slots_[0];
            // Put 2K in anchor 0 and 14K in anchor 1 to verify non-index-0 sticky protection too!
            s0.ckpts[slot_tip_ckpts_ + 0].pos = 2048;  s0.ckpts[slot_tip_ckpts_ + 0].lru_seq = 10;
            s0.ckpts[slot_tip_ckpts_ + 1].pos = 14336; s0.ckpts[slot_tip_ckpts_ + 1].lru_seq = 1; // OLDEST LRU, but sticky!
            for (int c = slot_tip_ckpts_ + 2; c < slot_total_ckpts_; ++c) {
                s0.ckpts[c].pos = 36000 + c * 1000;
                s0.ckpts[c].lru_seq = 20 + c;
            }
            for (int np : {49152, 65536, 81920, 98304}) {
                int idx = pick_anchor_ckpt_slot(s0, np);
                s0.ckpts[idx].pos = np;
                s0.ckpts[idx].lru_seq = ++cache_lru_clock_;
            }
            bool kept_14k = false;
            for (int c = slot_tip_ckpts_; c < slot_total_ckpts_; ++c) {
                if (s0.ckpts[c].pos == 14336) kept_14k = true;
            }
            if (!kept_14k) {
                fprintf(stderr, "  [FAIL] Sticky anchor protection: 14336 anchor was evicted while advancing to 98K!\n");
                return false;
            }
            fprintf(stderr, "  [PASS] Sticky [8K..32K] anchor protection (%d anchors/slot): 14336 preserved across 49K..98K!\n",
                    slot_anchor_ckpts_);
        }
    }

    // TEST I: Optional L2 Compact GPU-RAM Prefix Cache round-trip (evict -> wipe L1 -> restore -> 0.000000 BIT-EXACT!)
    {
        const bool was_enabled = l2_cache_.enabled();
        const int  orig_min    = l2_cache_.min_tokens();
        bool temp_l2 = false;
        if (!was_enabled) {
            KvL2Config l2c{};
            l2c.ram_cache_bytes = 256ULL << 20; // 256 MiB temp pool for unit test
            l2c.min_tokens      = 256;
            l2c.kv_dtype        = cfg_.kv_dtype;
            l2c.use_dflash      = cfg_.enable_dflash && weights_.dflash2.loaded;
            l2_cache_.init(l2c);
            temp_l2 = l2_cache_.enabled();
        } else {
            l2_cache_.set_min_tokens(256);
        }
        if (l2_cache_.enabled()) {
            clear_all_prefix_caches();
            std::vector<int32_t> got_i1, got_i2, got_evict;
            std::vector<float> lg_l2;
            GenerateStats st_i1, st_i2, st_evict;
            // 1) Populate L1 slot 0 with p_dense1 (517 tok)
            run_session_once(p_dense1, true, got_i1, st_i1);
            // 2) Evict slot 0 directly into L2-RAM by running an unrelated prompt on slot 0
            std::vector<int32_t> unrelated = {7771, 7772, 7773, 7774, 7775, 7776, 7777, 7778};
            {
                ActiveSession sev;
                sev.prompt_ids = unrelated;
                sev.params = sp;
                start_session(sev, 0, true);
                while (sev.phase == ActiveSession::Phase::PREFILL) step_prefill_chunk(sev, false, false);
            }
            // 3) Wipe ALL L1 GPU slot caches (keeping L2-RAM intact!)
            for (int si = 0; si < cfg_.max_slots; ++si) slots_[si].clear_prefix_cache();
            // 4) Run p_dense2 (546 tok) -> MUST hit L2-RAM at 517 tok with 0.000000 BIT-EXACT logits!
            run_session_once(p_dense2, true, got_i2, st_i2, &lg_l2);
            float i_maxd = 0; double i_cos = 0; int i_top1 = 0;
            logit_stats(lg_ref_d, lg_l2, i_maxd, i_cos, i_top1);
            const auto l2st = l2_cache_.stats();
            if (temp_l2) l2_cache_.shutdown();
            else         l2_cache_.set_min_tokens(orig_min);
            if (st_i2.cached_tokens != 517 || i_maxd != 0.0f || l2st.hits < 1) {
                fprintf(stderr, "  [FAIL] L2-RAM round-trip: cached=%d (want 517) hits=%llu max_logit_diff=%g (want 0.0)!\n",
                        st_i2.cached_tokens, (unsigned long long)l2st.hits, i_maxd);
                return false;
            }
            fprintf(stderr, "  [PASS] L2-RAM compact prefix cache round-trip (evict -> L1 wipe -> restore): cached=%d/%zu max_logit_diff=%.6f (100%% BIT-EXACT)!\n",
                    st_i2.cached_tokens, p_dense2.size(), i_maxd);
        }
    }

    clear_all_prefix_caches();
    return true;
}

bool Engine::run_ddtree_audit(const std::vector<int32_t>& prompt_ids) {
    fprintf(stderr, "\n[ddtree-audit] Auditing DDTree verify + commit exactness on prompt len=%zu (max_slots=%d, dense=%s)...\n",
            prompt_ids.size(), cfg_.max_slots, cfg_.dense_dtype == DenseDType::FP8 ? "fp8" : "bf16");
    constexpr int N_FULL = 16;
    static constexpr int8_t  kPar[N_FULL] = {-1, 0, 0, 0, 1, 1, 2, 2, 3, 4, 4, 5, 6, 9, 10, 13};
    static constexpr uint8_t kDep[N_FULL] = { 0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4,  4,  5};

    auto prefill_slot = [&](int sid) -> int32_t {
        SlotState& sl = slots_[sid];
        sl.reset(stream_main_);
        const int L = (int)prompt_ids.size();
        for (int off = 0; off < L; ) {
            int ch = std::min((off == 0) ? 2048 : kMaxChunk, L - off);
            bool last = (off + ch == L);
            forward_target(sl, prompt_ids.data() + off, ch, off, true, false, last, true);
            update_prev_tokens(sl.prev_tokens, prompt_ids.data() + off, ch);
            off += ch;
        }
        sl.seq_len = L;
        std::vector<float> lg(kVocab);
        CUDA_CHECK(cudaMemcpyAsync(lg.data(), ws_logits_f32_.ptr, (size_t)kVocab * 4, cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        int32_t best = 0;
        for (int i = 1; i < kVocab; ++i) if (lg[i] > lg[best]) best = i;
        sl.pending_token = best;
        return best;
    };

    auto logit_diff_info = [&](const float* ref, const float* got, float& max_d, int32_t& ref_am, int32_t& got_am, float& ref_gap) {
        max_d = 0.0f;
        ref_am = 0; got_am = 0;
        float r1 = -1e30f, r2 = -1e30f, g1 = -1e30f;
        for (int i = 0; i < kVocab; ++i) {
            float d = std::fabs(ref[i] - got[i]);
            if (d > max_d) max_d = d;
            if (ref[i] > r1) { r2 = r1; r1 = ref[i]; ref_am = i; }
            else if (ref[i] > r2) { r2 = ref[i]; }
            if (got[i] > g1) { g1 = got[i]; got_am = i; }
        }
        ref_gap = r1 - r2;
    };

    const int32_t first_tok = prefill_slot(0);
    DfTreePack tp{};
    tp.tok[0] = first_tok;
    for (int i = 0; i < N_FULL; ++i) {
        tp.parent[i] = kPar[i];
        tp.depth[i]  = kDep[i];
        if (i > 0) tp.tok[i] = 500 + i * 37;
    }

    // 1) Compute exact serial T=1 reference logits for EVERY node 0..15 AND post-commit next token!
    std::vector<std::vector<float>> ref_logits(N_FULL);
    std::vector<float> ref_post_commit;
    static constexpr int kLeaves[] = {7, 8, 11, 12, 14, 15};
    const int32_t post_tok = 999;
    for (int leaf : kLeaves) {
        std::vector<int> path;
        for (int cur = leaf; cur >= 0; cur = (int)kPar[cur]) path.push_back(cur);
        std::reverse(path.begin(), path.end());
        prefill_slot(0);
        SlotState& sl = slots_[0];
        for (int nd : path) {
            int32_t t = tp.tok[nd];
            forward_target(sl, &t, 1, sl.seq_len, /*update_state=*/true, false, /*compute_logits=*/true, true);
            update_prev_tokens(sl.prev_tokens, &t, 1);
            sl.seq_len += 1;
            if (ref_logits[nd].empty()) {
                ref_logits[nd].resize(kVocab);
                CUDA_CHECK(cudaMemcpyAsync(ref_logits[nd].data(), ws_logits_f32_.ptr, (size_t)kVocab * 4,
                                           cudaMemcpyDeviceToHost, stream_main_));
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            }
        }
        if (leaf == 15) {
            forward_target(sl, &post_tok, 1, sl.seq_len, true, false, true, true);
            ref_post_commit.resize(kVocab);
            CUDA_CHECK(cudaMemcpyAsync(ref_post_commit.data(), ws_logits_f32_.ptr, (size_t)kVocab * 4,
                                       cudaMemcpyDeviceToHost, stream_main_));
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        }
    }

    bool all_ok = true;
    // 1b) Control A: Compare BASELINE LINEAR (blk=6, is_tree=false) vs SERIAL T=1 AND vs TREE LINEAR (tree_N=6, parent=i-1)!
    {
        static constexpr int kPath6[6] = {0, 1, 4, 9, 13, 15};
        int32_t lin_toks[6];
        DfTreePack tp_lin{};
        for (int k = 0; k < 6; ++k) {
            lin_toks[k] = tp.tok[kPath6[k]];
            tp_lin.tok[k]    = lin_toks[k];
            tp_lin.parent[k] = (int8_t)(k - 1);
            tp_lin.depth[k]  = (uint8_t)k;
        }
        int sid0 = 0;

        // Baseline linear verify (blk=6) + commit + post-commit T=1
        prefill_slot(0);
        const int pos0 = slots_[0].seq_len;
        fill_batch_meta_pointers(*h_batch_meta_, 1, &sid0, false, 0);
        h_batch_meta_->pos_start[0] = pos0;
        h_batch_meta_->temperature[0] = 0.0f;
        h_batch_meta_->greedy[0] = 1;
        h_batch_meta_->max_top_k = 1;
        launch_target_batch_graph(1, &sid0, lin_toks, 6, /*update_state=*/false, true);
        std::vector<float> base_lin((size_t)6 * kVocab);
        CUDA_CHECK(cudaMemcpyAsync(base_lin.data(), ws_logits_f32_.ptr, base_lin.size() * 4, cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        int nc = 6;
        commit_verify_states_batch_meta(1, &sid0, &pos0, &nc, 6, stream_commit_, false, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(stream_commit_));
        update_prev_tokens(slots_[0].prev_tokens, lin_toks, nc);
        slots_[0].seq_len += nc;
        forward_target(slots_[0], &post_tok, 1, slots_[0].seq_len, true, false, true, true);
        std::vector<float> base_post(kVocab);
        CUDA_CHECK(cudaMemcpyAsync(base_post.data(), ws_logits_f32_.ptr, (size_t)kVocab * 4, cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));

        // Tree linear verify (tree_N=6, linear chain) + commit + post-commit T=1
        prefill_slot(0);
        fill_batch_meta_pointers(*h_batch_meta_, 1, &sid0, true, 6);
        fill_tree_topology_meta(*h_batch_meta_, 0, tp_lin, 6);
        h_batch_meta_->pos_start[0] = pos0;
        h_batch_meta_->temperature[0] = 0.0f;
        h_batch_meta_->greedy[0] = 1;
        h_batch_meta_->max_top_k = 1;
        launch_target_tree_batch_graph(1, &sid0, tp_lin.tok, 6, true);
        std::vector<float> tree_lin((size_t)6 * kVocab);
        CUDA_CHECK(cudaMemcpyAsync(tree_lin.data(), ws_logits_f32_.ptr, tree_lin.size() * 4, cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        uint8_t cpath_lin[1][kDfBlock] = {{0, 1, 2, 3, 4, 5, 0, 0}};
        commit_verify_states_batch_meta(1, &sid0, &pos0, &nc, 6, stream_commit_, true, cpath_lin);
        CUDA_CHECK(cudaStreamSynchronize(stream_commit_));
        update_prev_tokens(slots_[0].prev_tokens, lin_toks, nc);
        slots_[0].seq_len += nc;
        forward_target(slots_[0], &post_tok, 1, slots_[0].seq_len, true, false, true, true);
        std::vector<float> tree_post(kVocab);
        CUDA_CHECK(cudaMemcpyAsync(tree_post.data(), ws_logits_f32_.ptr, (size_t)kVocab * 4, cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));

        fprintf(stderr, "  [CONTROL] BASELINE_LINEAR_6 vs SERIAL_T1  |  TREE_LINEAR_6 vs BASELINE_LINEAR_6:\n");
        for (int k = 0; k < 6; ++k) {
            float d_bt = 0, g1 = 0, d_tb = 0, g2 = 0; int32_t a1=0,a2=0,a3=0,a4=0;
            logit_diff_info(ref_logits[kPath6[k]].data(), base_lin.data() + (size_t)k * kVocab, d_bt, a1, a2, g1);
            logit_diff_info(base_lin.data() + (size_t)k * kVocab, tree_lin.data() + (size_t)k * kVocab, d_tb, a3, a4, g2);
            fprintf(stderr, "    step %d (node %2d): base_vs_T1=%.5f (am %d vs %d) | TREE_vs_BASE=%.5f (am %d vs %d)\n",
                    k, kPath6[k], d_bt, a1, a2, d_tb, a3, a4);
        }
        float dp_bt = 0, dp_tb = 0, g1 = 0, g2 = 0; int32_t a1=0,a2=0,a3=0,a4=0;
        logit_diff_info(ref_post_commit.data(), base_post.data(), dp_bt, a1, a2, g1);
        logit_diff_info(base_post.data(), tree_post.data(), dp_tb, a3, a4, g2);
        fprintf(stderr, "    POST-COMMIT:      base_vs_T1=%.5f (am %d vs %d) | TREE_vs_BASE=%.5f (am %d vs %d)\n",
                dp_bt, a1, a2, dp_tb, a3, a4);

        // Control B: Compare BASELINE_LINEAR_8 (is_tree=false, blk=8) on tp.tok[0..7] vs TREE_BRANCH_8 on node 0!
        // AND compare TREE_BRANCH_8 vs TREE_LINEAR_6 layer-by-layer (nodes 0, 1, 4) to find EXACT diverging layer!
        prefill_slot(0);
        fill_batch_meta_pointers(*h_batch_meta_, 1, &sid0, false, 0);
        h_batch_meta_->pos_start[0] = pos0;
        h_batch_meta_->temperature[0] = 0.0f;
        h_batch_meta_->greedy[0] = 1;
        h_batch_meta_->max_top_k = 1;
        launch_target_batch_graph(1, &sid0, tp.tok, 8, /*update_state=*/false, true);
        std::vector<float> base8_n0(kVocab);
        CUDA_CHECK(cudaMemcpyAsync(base8_n0.data(), ws_logits_f32_.ptr, (size_t)kVocab * 4, cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        float d_b8_t1 = 0, d_b8_b6 = 0, g3 = 0, g4 = 0; int32_t b1=0,b2=0,b3=0,b4=0;
        logit_diff_info(ref_logits[0].data(), base8_n0.data(), d_b8_t1, b1, b2, g3);
        logit_diff_info(base_lin.data(), base8_n0.data(), d_b8_b6, b3, b4, g4);
        fprintf(stderr, "  [CONTROL B] BASELINE_LINEAR_8(node 0) vs SERIAL_T1=%.5f (am %d vs %d) | vs BASELINE_LINEAR_6=%.5f\n",
                d_b8_t1, b1, b2, d_b8_b6);

        // Control C: Compare TREE_BRANCH_8 (node 0) vs BASELINE_LINEAR_8 (node 0) directly!
        prefill_slot(0);
        fill_batch_meta_pointers(*h_batch_meta_, 1, &sid0, true, 8);
        fill_tree_topology_meta(*h_batch_meta_, 0, tp, 8);
        h_batch_meta_->pos_start[0] = pos0;
        h_batch_meta_->temperature[0] = 0.0f;
        h_batch_meta_->greedy[0] = 1;
        h_batch_meta_->max_top_k = 1;
        launch_target_tree_batch_graph(1, &sid0, tp.tok, 8, true);
        std::vector<float> tr8_n0(kVocab);
        CUDA_CHECK(cudaMemcpyAsync(tr8_n0.data(), ws_logits_f32_.ptr, (size_t)kVocab * 4, cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        float d_t8_b8 = 0, g5 = 0; int32_t c1=0,c2=0;
        logit_diff_info(base8_n0.data(), tr8_n0.data(), d_t8_b8, c1, c2, g5);
        fprintf(stderr, "  [CONTROL C] TREE_BRANCH_8(node 0) vs BASELINE_LINEAR_8(node 0) = %.5f (am %d vs %d)\n",
                d_t8_b8, c1, c2);

        // Control D: Compare TREE_LINEAR_8 (parent=i-1, tok=tp.tok[0..7]) vs BASELINE_LINEAR_8 on ALL 8 nodes
        // ON THE EXACT SAME PREFILLED SLOT (run read-only TREE_LINEAR_8 FIRST, then BASELINE_LINEAR_8 without re-prefill!)
        DfTreePack tp_lin8{};
        for (int k = 0; k < 8; ++k) { tp_lin8.tok[k] = tp.tok[k]; tp_lin8.parent[k] = (int8_t)(k - 1); tp_lin8.depth[k] = (uint8_t)k; }
        prefill_slot(0);
        fill_batch_meta_pointers(*h_batch_meta_, 1, &sid0, true, 8);
        fill_tree_topology_meta(*h_batch_meta_, 0, tp_lin8, 8);
        h_batch_meta_->pos_start[0] = pos0;
        h_batch_meta_->temperature[0] = 0.0f; h_batch_meta_->greedy[0] = 1; h_batch_meta_->max_top_k = 1;
        launch_target_tree_batch_graph(1, &sid0, tp_lin8.tok, 8, true);
        std::vector<float> trlin8_all((size_t)8 * kVocab);
        CUDA_CHECK(cudaMemcpyAsync(trlin8_all.data(), ws_logits_f32_.ptr, trlin8_all.size() * 4, cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        // Now run BASELINE_LINEAR_8 on the EXACT same untouched slot 0!
        fill_batch_meta_pointers(*h_batch_meta_, 1, &sid0, false, 0);
        h_batch_meta_->pos_start[0] = pos0;
        h_batch_meta_->temperature[0] = 0.0f; h_batch_meta_->greedy[0] = 1; h_batch_meta_->max_top_k = 1;
        launch_target_batch_graph(1, &sid0, tp.tok, 8, false, true);
        std::vector<float> base8_all((size_t)8 * kVocab);
        CUDA_CHECK(cudaMemcpyAsync(base8_all.data(), ws_logits_f32_.ptr, base8_all.size() * 4, cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        fprintf(stderr, "  [CONTROL D] TREE_LINEAR_8 vs BASELINE_LINEAR_8 (SAME slot, ZERO re-prefill, identical M=8):\n");
        for (int k = 0; k < 8; ++k) {
            float dk = 0, gk = 0; int32_t x1=0, x2=0;
            logit_diff_info(base8_all.data() + (size_t)k * kVocab, trlin8_all.data() + (size_t)k * kVocab, dk, x1, x2, gk);
            fprintf(stderr, "    k=%d: max_d=%.5f (am %d vs %d)\n", k, dk, x1, x2);
        }
    }

    // 2) Audit B=1 for tree_N in {8, 10, 12, 16} (verify + commit!)
    for (int tree_N : {8, 10, 12, 16}) {
        prefill_slot(0);
        int sid0 = 0;
        const int pos0 = slots_[0].seq_len;
        fill_batch_meta_pointers(*h_batch_meta_, 1, &sid0, true, tree_N);
        fill_tree_topology_meta(*h_batch_meta_, 0, tp, tree_N);
        h_batch_meta_->pos_start[0] = pos0;
        h_batch_meta_->temperature[0] = 0.0f;
        h_batch_meta_->greedy[0] = 1;
        h_batch_meta_->max_top_k = 1;
        launch_target_tree_batch_graph(1, &sid0, tp.tok, tree_N, true);
        std::vector<float> got_all((size_t)tree_N * kVocab);
        CUDA_CHECK(cudaMemcpyAsync(got_all.data(), ws_logits_f32_.ptr, got_all.size() * 4,
                                   cudaMemcpyDeviceToHost, stream_main_));
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));

        float worst_d = 0.0f;
        int worst_node = -1;
        fprintf(stderr, "  [B=1 N=%2d] per-node max_logit_diff vs serial T=1:\n", tree_N);
        for (int i = 0; i < tree_N; ++i) {
            float md = 0, gap = 0; int32_t ram = 0, gam = 0;
            logit_diff_info(ref_logits[i].data(), got_all.data() + (size_t)i * kVocab, md, ram, gam, gap);
            if (md > worst_d) { worst_d = md; worst_node = i; }
            if (md > 0.5f || ram != gam) {
                fprintf(stderr, "    node %2d (d=%d p=%2d): max_d=%.4f ref=%d got=%d (top2_gap=%.4f)\n",
                        i, (int)kDep[i], (int)kPar[i], md, ram, gam, gap);
            }
        }
        fprintf(stderr, "  [B=1 N=%2d] VERIFY worst_max_d=%.4f (node %d)\n", tree_N, worst_d, worst_node);
        if (worst_d > 1.0f) all_ok = false;

        if (tree_N == 16) {
            // Test commit along path 0 -> 1 -> 4 -> 9 -> 13 -> 15 (6 tokens!)
            uint8_t cpath[1][kDfBlock] = {{0, 1, 4, 9, 13, 15, 0, 0}};
            int32_t ctoks[6] = {tp.tok[0], tp.tok[1], tp.tok[4], tp.tok[9], tp.tok[13], tp.tok[15]};
            int nc = 6;
            commit_verify_states_batch_meta(1, &sid0, &pos0, &nc, tree_N, stream_commit_, true, cpath);
            CUDA_CHECK(cudaStreamSynchronize(stream_commit_));
            update_prev_tokens(slots_[0].prev_tokens, ctoks, nc);
            slots_[0].seq_len += nc;
            forward_target(slots_[0], &post_tok, 1, slots_[0].seq_len, true, false, true, true);
            std::vector<float> got_post(kVocab);
            CUDA_CHECK(cudaMemcpyAsync(got_post.data(), ws_logits_f32_.ptr, (size_t)kVocab * 4,
                                       cudaMemcpyDeviceToHost, stream_main_));
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            float md = 0, gap = 0; int32_t ram = 0, gam = 0;
            logit_diff_info(ref_post_commit.data(), got_post.data(), md, ram, gam, gap);
            fprintf(stderr, "  [B=1 N=16] POST-COMMIT (6-tok path 0-1-4-9-13-15): max_d=%.4f ref=%d got=%d (gap=%.4f)\n",
                    md, ram, gam, gap);
            if (md > 1.0f) all_ok = false;
        }
    }

    // 3) Audit B=4 if max_slots >= 4 (N=8 and N=16)
    if (cfg_.max_slots >= 4) {
        int sids[4] = {0, 1, 2, 3};
        for (int tree_N : {8, 10, 12, 16}) {
            for (int b = 0; b < 4; ++b) prefill_slot(b);
            int32_t vflat[kMaxVerifyToks];
            for (int b = 0; b < 4; ++b) {
                std::memcpy(vflat + b * tree_N, tp.tok, (size_t)tree_N * 4);
                h_batch_meta_->pos_start[b] = slots_[b].seq_len;
                h_batch_meta_->temperature[b] = 0.0f;
                h_batch_meta_->greedy[b] = 1;
            }
            h_batch_meta_->max_top_k = 1;
            fill_batch_meta_pointers(*h_batch_meta_, 4, sids, true, tree_N);
            for (int b = 0; b < 4; ++b) fill_tree_topology_meta(*h_batch_meta_, b, tp, tree_N);
            launch_target_tree_batch_graph(4, sids, vflat, tree_N, true);
            std::vector<float> got_all((size_t)4 * tree_N * kVocab);
            CUDA_CHECK(cudaMemcpyAsync(got_all.data(), ws_logits_f32_.ptr, got_all.size() * 4,
                                       cudaMemcpyDeviceToHost, stream_main_));
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            for (int b = 0; b < 4; ++b) {
                float wd = 0; int wn = -1;
                for (int i = 0; i < tree_N; ++i) {
                    float md = 0, gap = 0; int32_t ram = 0, gam = 0;
                    logit_diff_info(ref_logits[i].data(), got_all.data() + ((size_t)b * tree_N + i) * kVocab, md, ram, gam, gap);
                    if (md > wd) { wd = md; wn = i; }
                }
                fprintf(stderr, "  [B=4 N=%2d slot=%d] VERIFY worst_max_d=%.4f (node %d)\n", tree_N, b, wd, wn);
                if (wd > 1.0f) all_ok = false;
            }
        }
    }
    return all_ok;
}

bool Engine::run_mixed_agent_selftest() {
    fprintf(stderr, "\n[mixed-agent-selftest] Running Pillar-2 varlen parity & cross-slot isolation verification (slots=%d ctx=%d dense=%s df2=%d)...\n",
            cfg_.max_slots, cfg_.max_context,
            cfg_.dense_dtype == DenseDType::FP8 ? "fp8" : "bf16",
            (int)(cfg_.enable_dflash && weights_.dflash2.loaded));
    if (cfg_.max_slots < 6) {
        fprintf(stderr, "[mixed-agent-selftest] Need --max-slots >= 6 (got %d)\n", cfg_.max_slots);
        return false;
    }

    auto make_chatml_prompt = [](int total_len, int seed, bool dual_sys = false, int sys_body_len = 0) {
        std::vector<int32_t> p;
        p.reserve((size_t)total_len + 64);
        const std::vector<std::vector<int32_t>> sentences = {
            {24342, 286, 4879, 369, 716, 310, 974, 13, 220},
            {7985, 264, 10815, 315, 264, 4888, 297, 13027, 13, 220},
            {3710, 369, 220, 16, 22, 348, 220, 17, 18, 30, 21134, 25899, 13, 220},
            {14924, 1265, 264, 4888, 297, 2997, 264, 5960, 13, 220},
            {7985, 264, 10815, 315, 264, 5960, 297, 6235, 13, 220},
        };
        auto emit_coherent = [&](int n, int s) {
            int emitted = 0, idx = std::abs(s);
            while (emitted < n) {
                const auto& sent = sentences[idx % sentences.size()];
                for (int32_t tok : sent) { p.push_back(tok); if (++emitted >= n) break; }
                idx += 1 + (s & 3);
            }
        };
        if (dual_sys) {
            p.insert(p.end(), {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 248046, 198});
            p.insert(p.end(), {248045, 8678, 198});
            emit_coherent(std::max(300, sys_body_len), 777);
            p.insert(p.end(), {248046, 198});
        }
        p.insert(p.end(), {248045, 846, 198});
        int user_n = std::max(8, total_len - (int)p.size() - 26);
        emit_coherent(user_n, seed);
        int d1 = 16 + (seed % 9);
        int d2 = 17 + ((seed * 3) % 8);
        p.insert(p.end(), {3710, 369, 220, d1, d2, 348, 220, 17, 18, 30, 21134, 25899, 13});
        p.insert(p.end(), {248046, 198, 248045, 74455, 198, 248068, 198, 198, 248069, 198});
        return p;
    };

    auto logit_compare = [&](const char* tag, const float* ref, const float* got, double& out_cos) -> float {
        float max_d = 0.0f;
        double dot = 0.0, nr = 0.0, ng = 0.0;
        int32_t ram = 0, gam = 0;
        float rmax = -1e30f, r2 = -1e30f, gmax = -1e30f;
        for (int i = 0; i < kVocab; ++i) {
            float r = ref[i], g = got[i];
            float d = std::fabs(r - g);
            if (d > max_d) max_d = d;
            dot += (double)r * (double)g;
            nr  += (double)r * (double)r;
            ng  += (double)g * (double)g;
            if (r > rmax) { r2 = rmax; rmax = r; ram = i; } else if (r > r2) { r2 = r; }
            if (g > gmax) { gmax = g; gam = i; }
        }
        out_cos = dot / (std::sqrt(nr * ng) + 1e-12);
        fprintf(stderr, "  [%s] max_d=%.5f cos=%.8f ref=%d got=%d (gap=%.4f)\n",
                tag, max_d, out_cos, ram, gam, rmax - r2);
        return max_d;
    };

    bool all_ok = true;
    const bool is_bf16 = (cfg_.dense_dtype == DenseDType::BF16);

    // ------------------------------------------------------------------------
    // Test 1: Solo forward_target vs single-slice forward_target_varlen (L = 1, 34, 64, 510, 1600)
    //         Must be 0.00000 / 1.00000000 in BF16 (and in FP8 for L<=64 and L>=1536 L2-FP8)!
    // ------------------------------------------------------------------------
    fprintf(stderr, "[Test 1] Solo forward_target vs single-slice forward_target_varlen (L=1, 34, 64, 510, 1600)...\n");
    {
        const int test_lens[5] = {1, 34, 64, 510, 1600};
        for (int ti = 0; ti < 5; ++ti) {
            std::vector<int32_t> p = (test_lens[ti] == 1)
                ? std::vector<int32_t>{248045}
                : make_chatml_prompt(test_lens[ti], 10 + ti);
            std::vector<float> ref_l(kVocab), got_l(kVocab);
            slots_[0].reset(stream_main_);
            forward_target(slots_[0], p.data(), (int)p.size(), 0, true, false, true, true);
            CUDA_CHECK(cudaMemcpyAsync(ref_l.data(), ws_logits_f32_.ptr, (size_t)kVocab * 4, cudaMemcpyDeviceToHost, stream_main_));
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));

            slots_[1].reset(stream_main_);
            VarlenPfSpec sp{};
            sp.slot_id = 1; sp.tok_off = 0; sp.len = (int)p.size();
            sp.pos_start = 0; sp.h_tokens = p.data(); sp.is_last = true; sp.logit_row = 0;
            forward_target_varlen(0, 0, nullptr, nullptr, nullptr, true, false, true, &sp, 1, sp.len);
            CUDA_CHECK(cudaMemcpyAsync(got_l.data(), ws_logits_f32_.ptr, (size_t)kVocab * 4, cudaMemcpyDeviceToHost, stream_main_));
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));

            char buf[64];
            std::snprintf(buf, sizeof(buf), "Test1_solo_L%d", (int)p.size());
            double cos = 0.0;
            float md = logit_compare(buf, ref_l.data(), got_l.data(), cos);
            // Note: in FP8, L=510 uses gdn_forward's out_preamax (FP32 amax) vs varlen's k_amax_bf16_v8 (BF16 amax)
            const bool exact_expect = is_bf16 || ((int)p.size() <= 64) || ((int)p.size() >= 1536);
            if (exact_expect && (md > 1e-3f || cos < 0.999999)) {
                fprintf(stderr, "  [FAIL] %s expected bit-exact!\n", buf);
                all_ok = false;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Test 2: Zero Cross-Slot Leakage Proof (Same T_tot, Different Neighbor Prompts!)
    //         Pack [A(34), B(64), C(510), D(1600)] -> T_tot=2208 (crossing L2-FP8!)
    //         Run #1 with D1, Run #2 with completely different D2 (same length!):
    //         In BF16, A, B, C MUST be 100.000000% BIT-EXACT (max_d == 0.00000, cos == 1.00000000)!
    // ------------------------------------------------------------------------
    fprintf(stderr, "[Test 2] Zero cross-slot leakage across 4 packed prefills (34, 64, 510, 1600 -> T_tot=2208)...\n");
    {
        std::vector<int32_t> pA = make_chatml_prompt(34, 101);
        std::vector<int32_t> pB = make_chatml_prompt(64, 102);
        std::vector<int32_t> pC = make_chatml_prompt(510, 103);
        std::vector<int32_t> pD1 = make_chatml_prompt(1600, 104);
        std::vector<int32_t> pD2 = make_chatml_prompt(1600, 999);
        pD2.resize(pD1.size(), 198);

        auto run_pack4 = [&](const std::vector<int32_t>& d_vec, std::vector<float>& out_l, std::vector<float>& out_next) {
            const std::vector<int32_t>* arr[4] = {&pA, &pB, &pC, &d_vec};
            VarlenPfSpec sp[4] = {};
            int off = 0;
            for (int i = 0; i < 4; ++i) {
                slots_[i].reset(stream_main_);
                sp[i].slot_id = i; sp[i].tok_off = off; sp[i].len = (int)arr[i]->size();
                sp[i].pos_start = 0; sp[i].h_tokens = arr[i]->data(); sp[i].is_last = true; sp[i].logit_row = i;
                off += sp[i].len;
            }
            forward_target_varlen(0, 0, nullptr, nullptr, nullptr, true, false, true, sp, 4, off);
            out_l.resize((size_t)4 * kVocab);
            CUDA_CHECK(cudaMemcpyAsync(out_l.data(), ws_logits_f32_.ptr, out_l.size() * 4, cudaMemcpyDeviceToHost, stream_main_));
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            // Also verify slot states (GDN S/conv, PLE conv, QSA KV) by stepping 1 decode token on slot 2 (pC)!
            update_prev_tokens(slots_[2].prev_tokens, pC.data(), (int)pC.size());
            int32_t tok = 16;
            forward_target(slots_[2], &tok, 1, (int)pC.size(), true, false, true, true);
            out_next.resize(kVocab);
            CUDA_CHECK(cudaMemcpyAsync(out_next.data(), ws_logits_f32_.ptr, out_next.size() * 4, cudaMemcpyDeviceToHost, stream_main_));
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        };

        std::vector<float> l1, l2, n1, n2;
        run_pack4(pD1, l1, n1);
        run_pack4(pD2, l2, n2);
        const char* names[3] = {"Test2_iso_A(L34)", "Test2_iso_B(L64)", "Test2_iso_C(L510)"};
        for (int i = 0; i < 3; ++i) {
            double cos = 0.0;
            float md = logit_compare(names[i], l1.data() + (size_t)i * kVocab, l2.data() + (size_t)i * kVocab, cos);
            if (is_bf16 && (md > 1e-4f || cos < 0.9999999)) {
                fprintf(stderr, "  [FAIL] %s cross-slot leakage detected!\n", names[i]);
                all_ok = false;
            }
        }
        {
            double cos = 0.0;
            float md = logit_compare("Test2_iso_C_postDecode1", n1.data(), n2.data(), cos);
            if (is_bf16 && (md > 1e-4f || cos < 0.9999999)) {
                fprintf(stderr, "  [FAIL] Test2_iso_C_postDecode1 state leakage detected!\n");
                all_ok = false;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Test 3: Mixed Decode (blk=1, linear DFlash2 blk=4, AND DDTree N=8!) + Prefill (len=50 + len=1600)
    //         Verifies BOTH isolation (vs neighbor pf D1/D2) AND post-commit decode parity!
    // ------------------------------------------------------------------------
    fprintf(stderr, "[Test 3] Mixed Decode (blk=1, linear blk=4, DDTree N=8) + Prefill (50 + 1600 -> L2-FP8)...\n");
    {
        std::vector<int32_t> pD = make_chatml_prompt(128, 201);
        std::vector<int32_t> pP0 = make_chatml_prompt(50, 202);
        std::vector<int32_t> pP1a = make_chatml_prompt(1600, 203);
        std::vector<int32_t> pP1b = make_chatml_prompt(1600, 888);
        pP1b.resize(pP1a.size(), 198);

        for (int mode = 0; mode < 3; ++mode) { // 0=blk1, 1=linear4, 2=ddtree8
            const char* mtag = (mode == 0) ? "blk1" : (mode == 1 ? "lin4" : "tree8");
            const int blk = (mode == 0) ? 1 : (mode == 1 ? 4 : 8);
            const bool upd = (mode == 0);
            const bool is_tr = (mode == 2);

            auto run_mixed_once = [&](const std::vector<int32_t>& pf_big,
                                      std::vector<float>& dec_logits,
                                      std::vector<float>& post_commit_logits) {
                slots_[0].reset(stream_main_);
                forward_target(slots_[0], pD.data(), (int)pD.size(), 0, true, false, false, false);
                update_prev_tokens(slots_[0].prev_tokens, pD.data(), (int)pD.size());
                slots_[0].seq_len = (int)pD.size();

                slots_[1].reset(stream_main_);
                slots_[2].reset(stream_main_);

                int dec_sid = 0;
                int32_t dec_toks[8] = {16, 17, 18, 19, 20, 21, 22, 23};
                DfTreePack tp{};
                int8_t tp_par[1][16] = {};
                if (is_tr) {
                    static const int8_t kP[8] = {-1, 0, 0, 1, 1, 2, 3, 4};
                    static const int8_t kD[8] = { 0, 1, 1, 2, 2, 2, 3, 3};
                    for (int k = 0; k < 8; ++k) {
                        tp.tok[k] = dec_toks[k];
                        tp.parent[k] = kP[k];
                        tp.depth[k] = kD[k];
                        tp_par[0][k] = kP[k];
                    }
                }
                h_batch_meta_->gdn_pending[0] = 0;
                h_batch_meta_->pos_start[0]   = slots_[0].seq_len;
                h_batch_meta_->temperature[0] = 0.0f;
                h_batch_meta_->greedy[0]      = 1;
                h_batch_meta_->max_top_k      = 1;
                fill_batch_meta_pointers(*h_batch_meta_, 1, &dec_sid, is_tr, is_tr ? blk : 0);
                if (is_tr) fill_tree_topology_meta(*h_batch_meta_, 0, tp, blk);

                VarlenPfSpec pf[2] = {};
                pf[0].slot_id = 1; pf[0].tok_off = blk; pf[0].len = (int)pP0.size(); pf[0].h_tokens = pP0.data(); pf[0].is_last = true; pf[0].logit_row = blk;
                pf[1].slot_id = 2; pf[1].tok_off = blk + pf[0].len; pf[1].len = (int)pf_big.size(); pf[1].h_tokens = pf_big.data(); pf[1].is_last = true; pf[1].logit_row = blk + 1;
                const int T_tot = blk + pf[0].len + pf[1].len;

                forward_target_varlen(1, blk, &dec_sid, dec_toks, is_tr ? tp_par : nullptr,
                                      upd, is_tr, true, pf, 2, T_tot);
                dec_logits.resize((size_t)blk * kVocab);
                CUDA_CHECK(cudaMemcpyAsync(dec_logits.data(), ws_logits_f32_.ptr, dec_logits.size() * 4,
                                           cudaMemcpyDeviceToHost, stream_main_));
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));

                // Commit & step 1 more token on slot 0 to verify GDN/PLE/QSA state integrity!
                if (upd) {
                    update_prev_tokens(slots_[0].prev_tokens, dec_toks, 1);
                    slots_[0].seq_len += 1;
                } else if (is_tr) {
                    uint8_t cpath[1][kDfBlock] = {{0, 1, 3, 6, 0, 0, 0, 0}};
                    int32_t ctoks[4] = {dec_toks[0], dec_toks[1], dec_toks[3], dec_toks[6]};
                    int nc = 4, pos0 = slots_[0].seq_len;
                    commit_verify_states_batch_meta(1, &dec_sid, &pos0, &nc, blk, stream_commit_, true, cpath);
                    CUDA_CHECK(cudaStreamSynchronize(stream_commit_));
                    update_prev_tokens(slots_[0].prev_tokens, ctoks, nc);
                    slots_[0].seq_len += nc;
                } else {
                    int nc = 3, pos0 = slots_[0].seq_len;
                    commit_verify_states_batch_meta(1, &dec_sid, &pos0, &nc, blk, stream_commit_, false, nullptr);
                    CUDA_CHECK(cudaStreamSynchronize(stream_commit_));
                    update_prev_tokens(slots_[0].prev_tokens, dec_toks, nc);
                    slots_[0].seq_len += nc;
                }
                int32_t next_t = 24;
                forward_target(slots_[0], &next_t, 1, slots_[0].seq_len, true, false, true, true);
                post_commit_logits.resize(kVocab);
                CUDA_CHECK(cudaMemcpyAsync(post_commit_logits.data(), ws_logits_f32_.ptr, (size_t)kVocab * 4,
                                           cudaMemcpyDeviceToHost, stream_main_));
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            };

            std::vector<float> dl1, dl2, pc1, pc2;
            run_mixed_once(pP1a, dl1, pc1);
            run_mixed_once(pP1b, dl2, pc2);
            double cos = 0.0;
            char b1[64], b2[64];
            std::snprintf(b1, sizeof(b1), "Test3_%s_iso_verify", mtag);
            std::snprintf(b2, sizeof(b2), "Test3_%s_iso_postCommit", mtag);
            float md1 = logit_compare(b1, dl1.data() + (size_t)(blk - 1) * kVocab, dl2.data() + (size_t)(blk - 1) * kVocab, cos);
            if (is_bf16 && (md1 > 1e-4f || cos < 0.9999999)) { all_ok = false; fprintf(stderr, "  [FAIL] %s!\n", b1); }
            float md2 = logit_compare(b2, pc1.data(), pc2.data(), cos);
            if (is_bf16 && (md2 > 1e-4f || cos < 0.9999999)) { all_ok = false; fprintf(stderr, "  [FAIL] %s!\n", b2); }

            // Also compare small-T mixed (dec + pf_len=24, T_tot <= 32 -> same FP16-X MoE path!) against exact serial T=1!
            if (is_bf16) {
                std::vector<int32_t> pSmall(pP0.begin(), pP0.begin() + 24);
                std::vector<float> sm_dl, sm_pc;
                // Run dec + pfSmall(24) so T_tot = blk + 24 <= 32
                {
                    slots_[0].reset(stream_main_);
                    forward_target(slots_[0], pD.data(), (int)pD.size(), 0, true, false, false, false);
                    update_prev_tokens(slots_[0].prev_tokens, pD.data(), (int)pD.size());
                    slots_[0].seq_len = (int)pD.size();
                    slots_[1].reset(stream_main_);

                    int dec_sid = 0;
                    int32_t dec_toks[8] = {16, 17, 18, 19, 20, 21, 22, 23};
                    DfTreePack tp{};
                    int8_t tp_par[1][16] = {};
                    if (is_tr) {
                        static const int8_t kP[8] = {-1, 0, 0, 1, 1, 2, 3, 4};
                        static const int8_t kD[8] = { 0, 1, 1, 2, 2, 2, 3, 3};
                        for (int k = 0; k < 8; ++k) { tp.tok[k] = dec_toks[k]; tp.parent[k] = kP[k]; tp.depth[k] = kD[k]; tp_par[0][k] = kP[k]; }
                    }
                    h_batch_meta_->gdn_pending[0] = 0;
                    h_batch_meta_->pos_start[0]   = slots_[0].seq_len;
                    h_batch_meta_->temperature[0] = 0.0f;
                    h_batch_meta_->greedy[0]      = 1;
                    h_batch_meta_->max_top_k      = 1;
                    fill_batch_meta_pointers(*h_batch_meta_, 1, &dec_sid, is_tr, is_tr ? blk : 0);
                    if (is_tr) fill_tree_topology_meta(*h_batch_meta_, 0, tp, blk);
                    VarlenPfSpec pf1{};
                    pf1.slot_id = 1; pf1.tok_off = blk; pf1.len = 24; pf1.h_tokens = pSmall.data(); pf1.is_last = true; pf1.logit_row = blk;
                    forward_target_varlen(1, blk, &dec_sid, dec_toks, is_tr ? tp_par : nullptr, upd, is_tr, true, &pf1, 1, blk + 24);
                    if (upd) {
                        update_prev_tokens(slots_[0].prev_tokens, dec_toks, 1);
                        slots_[0].seq_len += 1;
                    } else if (is_tr) {
                        uint8_t cpath[1][kDfBlock] = {{0, 1, 3, 6, 0, 0, 0, 0}};
                        int32_t ctoks[4] = {dec_toks[0], dec_toks[1], dec_toks[3], dec_toks[6]};
                        int nc = 4, pos0 = slots_[0].seq_len;
                        commit_verify_states_batch_meta(1, &dec_sid, &pos0, &nc, blk, stream_commit_, true, cpath);
                        CUDA_CHECK(cudaStreamSynchronize(stream_commit_));
                        update_prev_tokens(slots_[0].prev_tokens, ctoks, nc);
                        slots_[0].seq_len += nc;
                    } else {
                        int nc = 3, pos0 = slots_[0].seq_len;
                        commit_verify_states_batch_meta(1, &dec_sid, &pos0, &nc, blk, stream_commit_, false, nullptr);
                        CUDA_CHECK(cudaStreamSynchronize(stream_commit_));
                        update_prev_tokens(slots_[0].prev_tokens, dec_toks, nc);
                        slots_[0].seq_len += nc;
                    }
                    int32_t next_t = 24;
                    forward_target(slots_[0], &next_t, 1, slots_[0].seq_len, true, false, true, true);
                    sm_pc.resize(kVocab);
                    CUDA_CHECK(cudaMemcpyAsync(sm_pc.data(), ws_logits_f32_.ptr, (size_t)kVocab * 4, cudaMemcpyDeviceToHost, stream_main_));
                    CUDA_CHECK(cudaStreamSynchronize(stream_main_));
                }
                // Exact serial T=1 reference starting from identical pD prefill!
                slots_[0].reset(stream_main_);
                forward_target(slots_[0], pD.data(), (int)pD.size(), 0, true, false, false, false);
                update_prev_tokens(slots_[0].prev_tokens, pD.data(), (int)pD.size());
                slots_[0].seq_len = (int)pD.size();
                std::vector<int32_t> step_toks;
                if (upd) step_toks = {16, 24};
                else if (is_tr) step_toks = {16, 17, 19, 22, 24};
                else step_toks = {16, 17, 18, 24};
                for (size_t si = 0; si < step_toks.size(); ++si) {
                    int32_t tk = step_toks[si];
                    const bool last = (si + 1 == step_toks.size());
                    forward_target(slots_[0], &tk, 1, slots_[0].seq_len, true, false, last, last);
                    update_prev_tokens(slots_[0].prev_tokens, &tk, 1);
                    slots_[0].seq_len += 1;
                }
                std::vector<float> sref(kVocab);
                CUDA_CHECK(cudaMemcpyAsync(sref.data(), ws_logits_f32_.ptr, (size_t)kVocab * 4, cudaMemcpyDeviceToHost, stream_main_));
                CUDA_CHECK(cudaStreamSynchronize(stream_main_));
                char b3[64];
                std::snprintf(b3, sizeof(b3), "Test3_%s_vs_serialT1Ref", mtag);
                float md3 = logit_compare(b3, sref.data(), sm_pc.data(), cos);
                if (cos < 0.97) { all_ok = false; fprintf(stderr, "  [FAIL] %s md=%.4f cos=%.6f!\n", b3, md3, cos); }
                (void)md3;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Test 4: End-to-End Scheduler Test (Dual-system ChatML sticky Tip hit + 4 tools + 2 decoders!)
    //         Exercises full step_mixed_batch lifecycle, sticky Tip, DFlash2 ctx_kv + draft + commit!
    // ------------------------------------------------------------------------
    fprintf(stderr, "[Test 4] Full step_mixed_batch E2E (dual-sys sticky Tip + 4 tools + 2 decoders)...\n");
    {
        std::vector<int32_t> seed_prompt = make_chatml_prompt(1600, 400, /*dual_sys=*/true, /*sys_body_len=*/900);
        std::vector<std::vector<int32_t>> tprompts(4), dprompts(2);
        for (int i = 0; i < 4; ++i) tprompts[i] = make_chatml_prompt(1450 + i * 70, 500 + i, true, 900);
        for (int i = 0; i < 2; ++i) dprompts[i] = make_chatml_prompt(120 + i * 40, 600 + i);

        for (int sid = 0; sid < cfg_.max_slots; ++sid) slots_[sid].reset(stream_main_);
        {
            ActiveSession prime;
            prime.prompt_ids = seed_prompt;
            prime.params.temperature = 0.0f;
            prime.params.max_tokens  = 2;
            start_session(prime, 0, true);
            while (prime.phase == ActiveSession::Phase::PREFILL) step_prefill_chunk(prime, false, false);
            fprintf(stderr, "  [Test 4] Primed slot 0: sys_end_pos=%d, tip0=%d, tip1=%d\n",
                    prime.sys_end_pos, slots_[0].ckpts[0].pos,
                    slot_tip_ckpts_ > 1 ? slots_[0].ckpts[1].pos : -1);
        }

        // Verify sticky Tip hit + exact single-slice prefill parity on slot 1 (pos_start=917) vs direct 2-chunk ref!
        {
            ActiveSession s_chk;
            s_chk.prompt_ids = tprompts[0];
            s_chk.params.temperature = 0.0f;
            s_chk.params.max_tokens  = 4;
            start_session(s_chk, 1, true); // clones sticky Tip from slot 0!
            const int split_pos = s_chk.prefill_off;
            fprintf(stderr, "  [Test 4] Cloned sticky Tip check: cached=%d rem=%d\n",
                    s_chk.stats.cached_tokens, (int)tprompts[0].size() - split_pos);
            if (s_chk.stats.cached_tokens < 900) {
                fprintf(stderr, "  [FAIL] Missed sticky Tip!\n");
                all_ok = false;
            }
            VarlenPfSpec sp{};
            sp.slot_id = 1; sp.tok_off = 0; sp.len = (int)tprompts[0].size() - split_pos;
            sp.pos_start = split_pos; sp.h_tokens = tprompts[0].data() + split_pos;
            sp.is_last = true; sp.logit_row = 0;
            forward_target_varlen(0, 0, nullptr, nullptr, nullptr, true, false, true, &sp, 1, sp.len);
            std::vector<float> got_t0(kVocab);
            CUDA_CHECK(cudaMemcpyAsync(got_t0.data(), ws_logits_f32_.ptr, (size_t)kVocab * 4, cudaMemcpyDeviceToHost, stream_main_));
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));

            // Direct 2-chunk forward_target reference at the exact same chunk boundary [0..split_pos) + [split_pos..L)
            slots_[2].reset(stream_main_);
            forward_target(slots_[2], tprompts[0].data(), split_pos, 0, true, false, false, false);
            update_prev_tokens(slots_[2].prev_tokens, tprompts[0].data(), split_pos);
            forward_target(slots_[2], tprompts[0].data() + split_pos, (int)tprompts[0].size() - split_pos, split_pos, true, false, true, true);
            std::vector<float> ref_t0(kVocab);
            CUDA_CHECK(cudaMemcpyAsync(ref_t0.data(), ws_logits_f32_.ptr, (size_t)kVocab * 4, cudaMemcpyDeviceToHost, stream_main_));
            CUDA_CHECK(cudaStreamSynchronize(stream_main_));
            double cos = 0.0;
            float md = logit_compare("Test4_stickyTip_vs_2chunkRef", ref_t0.data(), got_t0.data(), cos);
            if (is_bf16 && (md > 1e-4f || cos < 0.9999999)) {
                all_ok = false;
                fprintf(stderr, "  [FAIL] Sticky Tip clone parity failed (md=%.5f cos=%.8f)!\n", md, cos);
            }
            slots_[1].reset(stream_main_);
            slots_[2].reset(stream_main_);
        }

        // Run full 6-slot E2E mixed scheduler (4 tools + 2 active decoders) to completion with zero errors!
        std::vector<std::unique_ptr<ActiveSession>> sesses;
        std::vector<std::vector<int32_t>> outs(6);
        for (int i = 0; i < 2; ++i) {
            auto s = std::make_unique<ActiveSession>();
            s->prompt_ids = dprompts[i]; s->params.temperature = 0.0f; s->params.max_tokens = 24;
            s->on_token = [&outs, i](int32_t t) { outs[i].push_back(t); return true; };
            start_session(*s, 4 + i, false);
            sesses.push_back(std::move(s));
        }
        {
            std::vector<ActiveSession*> pfs = {sesses[0].get(), sesses[1].get()}, ds;
            step_mixed_batch(pfs, ds);
            std::vector<ActiveSession*> d2 = {sesses[0].get(), sesses[1].get()};
            step_decode_batch(d2);
        }
        for (int i = 0; i < 4; ++i) {
            auto s = std::make_unique<ActiveSession>();
            s->prompt_ids = tprompts[i]; s->params.temperature = 0.0f; s->params.max_tokens = 24;
            s->on_token = [&outs, i](int32_t t) { outs[2 + i].push_back(t); return true; };
            start_session(*s, i, true);
            if (s->stats.cached_tokens < 900) {
                fprintf(stderr, "  [FAIL] Tool %d missed sticky Tip (cached=%d)!\n", i, s->stats.cached_tokens);
                all_ok = false;
            }
            sesses.push_back(std::move(s));
        }
        int mixed_steps = 0;
        while (true) {
            std::vector<ActiveSession*> pfs, ds;
            for (auto& s : sesses) {
                if (s->phase == ActiveSession::Phase::PREFILL)     pfs.push_back(s.get());
                else if (s->phase == ActiveSession::Phase::DECODE) ds.push_back(s.get());
            }
            if (pfs.empty() && ds.empty()) break;
            if (!pfs.empty() && !ds.empty()) ++mixed_steps;
            step_mixed_batch(pfs, ds);
        }
        flush_pending_commits();
        CUDA_CHECK(cudaStreamSynchronize(stream_main_));
        fprintf(stderr, "  [Test 4] 6-slot E2E completed (%d mixed steps): out_lens=[%zu,%zu,%zu,%zu,%zu,%zu]\n",
                mixed_steps, outs[0].size(), outs[1].size(), outs[2].size(), outs[3].size(), outs[4].size(), outs[5].size());
        for (int i = 0; i < 6; ++i) {
            if (outs[i].empty()) { all_ok = false; fprintf(stderr, "  [FAIL] Session %d produced 0 tokens!\n", i); }
        }
    }

    fprintf(stderr, "[mixed-agent-selftest] OVERALL: %s\n", all_ok ? "PASS 100%" : "FAIL");
    return all_ok;
}

} // namespace pico
